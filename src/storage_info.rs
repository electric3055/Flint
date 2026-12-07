use std::path::Path;
use std::sync::{Condvar, Mutex};

/// Lightweight RAII concurrency gate for disk I/O.
///
/// - On SSDs / NVMe (`max_concurrent == 0`), `acquire()` is a zero-cost no-op.
/// - On spinning HDDs (`max_concurrent == 2`), limits concurrent disk reads to 2
///   (letting NCQ schedule seeks cleanly without 10-way head-thrashing) while
///   allowing all CPU worker threads to decode in parallel once bytes are in RAM.
pub struct IoLimiter {
    max_concurrent: usize,
    state: (Mutex<usize>, Condvar),
}

pub struct IoPermit<'a> {
    limiter: &'a IoLimiter,
}

impl IoLimiter {
    pub fn unlimited() -> Self {
        Self {
            max_concurrent: 0,
            state: (Mutex::new(0), Condvar::new()),
        }
    }

    pub fn limited(max_concurrent: usize) -> Self {
        Self {
            max_concurrent,
            state: (Mutex::new(0), Condvar::new()),
        }
    }

    pub fn acquire(&self) -> Option<IoPermit<'_>> {
        if self.max_concurrent == 0 {
            return None;
        }
        let (lock, cvar) = &self.state;
        let mut active = lock.lock().unwrap();
        while *active >= self.max_concurrent {
            active = cvar.wait(active).unwrap();
        }
        *active += 1;
        Some(IoPermit { limiter: self })
    }
}

impl Drop for IoPermit<'_> {
    fn drop(&mut self) {
        let (lock, cvar) = &self.limiter.state;
        if let Ok(mut active) = lock.lock() {
            *active = active.saturating_sub(1);
            cvar.notify_one();
        }
    }
}

/// Detect whether `path` resides on a spinning HDD (or encrypted virtual volume like VeraCrypt
/// whose underlying hardware seek-penalty is hidden) vs. an SSD/NVMe.
/// Cached per drive letter for the duration of the session and overridable via `set_hdd_override`.
pub fn is_hdd_path(path: &Path) -> bool {
    #[cfg(target_os = "windows")]
    {
        win32_seek_penalty::is_hdd_path(path)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = path;
        false
    }
}

/// Allow the user to manually toggle SSD vs HDD (2x I/O) mode per drive letter in-session
/// (useful for VeraCrypt volumes mounted on either an SSD or an HDD).
pub fn set_hdd_override(path: &Path, is_hdd: bool) {
    #[cfg(target_os = "windows")]
    {
        win32_seek_penalty::set_hdd_override(path, is_hdd);
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (path, is_hdd);
    }
}

#[cfg(target_os = "windows")]
mod win32_seek_penalty {
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::path::Path;
    use std::sync::{Mutex, OnceLock};

    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const OPEN_EXISTING: u32 = 3;
    const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;
    const STORAGE_DEVICE_SEEK_PENALTY_PROPERTY: u32 = 7;
    const PROPERTY_STANDARD_QUERY: u32 = 0;
    const DRIVE_REMOVABLE: u32 = 2;
    const DRIVE_REMOTE: u32 = 4;
    const DRIVE_CDROM: u32 = 5;

    #[repr(C)]
    struct StoragePropertyQuery {
        property_id: u32,
        query_type: u32,
        additional_parameters: [u8; 1],
    }

    #[repr(C)]
    struct DeviceSeekPenaltyDescriptor {
        version: u32,
        size: u32,
        incurs_seek_penalty: u8,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *mut c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: *mut c_void,
        ) -> *mut c_void;

        fn DeviceIoControl(
            h_device: *mut c_void,
            dw_io_control_code: u32,
            lp_in_buffer: *const c_void,
            n_in_buffer_size: u32,
            lp_out_buffer: *mut c_void,
            n_out_buffer_size: u32,
            lp_bytes_returned: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;

        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
        fn QueryDosDeviceW(
            lp_device_name: *const u16,
            lp_target_path: *mut u16,
            ucch_max: u32,
        ) -> u32;
    }

    static CACHE: OnceLock<Mutex<HashMap<char, bool>>> = OnceLock::new();

    fn extract_drive_letter(path: &Path) -> Option<char> {
        let s = path.to_string_lossy();
        let bytes = s.as_bytes();
        if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
            Some((bytes[0] as char).to_ascii_uppercase())
        } else {
            None
        }
    }

    pub fn set_hdd_override(path: &Path, is_hdd: bool) {
        if let Some(letter) = extract_drive_letter(path) {
            let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
            if let Ok(mut guard) = cache.lock() {
                guard.insert(letter, is_hdd);
            }
        }
    }

    pub fn is_hdd_path(path: &Path) -> bool {
        let Some(drive_letter) = extract_drive_letter(path) else {
            return false;
        };

        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock() {
            if let Some(&cached) = guard.get(&drive_letter) {
                return cached;
            }
        }

        let is_hdd = query_drive_seek_penalty(drive_letter);
        if let Ok(mut guard) = cache.lock() {
            guard.insert(drive_letter, is_hdd);
        }
        is_hdd
    }

    fn is_virtual_encrypted_volume(drive_letter: char) -> bool {
        let dev = format!("{}:", drive_letter);
        let wide_dev: Vec<u16> = dev.encode_utf16().chain(std::iter::once(0)).collect();
        let mut target = [0u16; 512];
        let len = unsafe {
            QueryDosDeviceW(wide_dev.as_ptr(), target.as_mut_ptr(), target.len() as u32)
        };
        if len == 0 {
            return false;
        }
        let end = target.iter().position(|&c| c == 0).unwrap_or(len as usize);
        let target_str = String::from_utf16_lossy(&target[..end]).to_ascii_lowercase();
        target_str.contains("veracrypt") || target_str.contains("truecrypt")
    }

    fn query_drive_seek_penalty(drive_letter: char) -> bool {
        let root = format!("{}:\\", drive_letter);
        let wide_root: Vec<u16> = root.encode_utf16().chain(std::iter::once(0)).collect();
        let dtype = unsafe { GetDriveTypeW(wide_root.as_ptr()) };

        if dtype == DRIVE_REMOTE || dtype == DRIVE_CDROM {
            return true;
        }

        let vol_path = format!("\\\\.\\{}:", drive_letter);
        let wide_vol: Vec<u16> = vol_path.encode_utf16().chain(std::iter::once(0)).collect();

        let invalid = -1isize as *mut c_void;
        let handle = unsafe {
            CreateFileW(
                wide_vol.as_ptr(),
                0,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null_mut(),
                OPEN_EXISTING,
                0,
                std::ptr::null_mut(),
            )
        };

        if handle == invalid || handle.is_null() {
            return dtype == DRIVE_REMOVABLE || is_virtual_encrypted_volume(drive_letter);
        }

        let query = StoragePropertyQuery {
            property_id: STORAGE_DEVICE_SEEK_PENALTY_PROPERTY,
            query_type: PROPERTY_STANDARD_QUERY,
            additional_parameters: [0],
        };
        let mut desc = DeviceSeekPenaltyDescriptor {
            version: 0,
            size: 0,
            incurs_seek_penalty: 0,
        };
        let mut bytes_returned: u32 = 0;

        let ok = unsafe {
            DeviceIoControl(
                handle,
                IOCTL_STORAGE_QUERY_PROPERTY,
                &query as *const _ as *const c_void,
                std::mem::size_of::<StoragePropertyQuery>() as u32,
                &mut desc as *mut _ as *mut c_void,
                std::mem::size_of::<DeviceSeekPenaltyDescriptor>() as u32,
                &mut bytes_returned,
                std::ptr::null_mut(),
            )
        };

        unsafe {
            CloseHandle(handle);
        }

        if ok != 0 && bytes_returned >= std::mem::size_of::<DeviceSeekPenaltyDescriptor>() as u32 {
            desc.incurs_seek_penalty != 0
        } else {
            // Virtual/encrypted volumes (VeraCrypt/TrueCrypt) and USB bridges that don't expose
            // seek-penalty descriptors default conservatively to HDD (2x I/O) and can be toggled in UI.
            dtype == DRIVE_REMOVABLE || is_virtual_encrypted_volume(drive_letter)
        }
    }
}
