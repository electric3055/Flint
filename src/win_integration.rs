//! Per-user Windows Shell Integration (HKCU — requires zero Admin/UAC elevation).
//!
//! - Registers supported image file associations (`OpenWithProgids` + `RegisteredApplications`)
//!   so Flint appears in Explorer's "Open with" menu, handles unassociated formats like `.jxl`
//!   directly, and can be set as default in Windows Default Apps.
//! - Registers "Open in Flint" on Explorer folder right-click (`Directory\shell` and
//!   `Directory\Background\shell`).
//! - Automatically refreshes executable paths if the portable `flint.exe` is moved.

pub const ASSOCIABLE_EXTENSIONS: &[&str] = &[
    "jpg", "jpeg", "jxl", "png", "webp", "heic", "heif", "hif", "avif", "gif", "bmp", "tif",
    "tiff", "cr3", "cr2", "nef", "nrw", "arw", "dng", "raf", "orf", "rw2", "pef", "srw",
];

#[cfg(windows)]
mod imp {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;

    type Hkey = isize;
    const HKEY_CURRENT_USER: Hkey = -2147483647_isize; // 0x80000001
    const KEY_WRITE: u32 = 0x20006;
    const REG_SZ: u32 = 1;
    const SHCNE_ASSOCCHANGED: i32 = 0x0800_0000;
    const SHCNF_IDLIST: u32 = 0x0000;

    #[link(name = "advapi32")]
    extern "system" {
        fn RegCreateKeyExW(
            hkey: Hkey,
            subkey: *const u16,
            reserved: u32,
            class: *const u16,
            options: u32,
            sam: u32,
            security: *const core::ffi::c_void,
            result: *mut Hkey,
            disposition: *mut u32,
        ) -> i32;
        fn RegSetValueExW(
            hkey: Hkey,
            value_name: *const u16,
            reserved: u32,
            reg_type: u32,
            data: *const u8,
            cb_data: u32,
        ) -> i32;
        fn RegDeleteTreeW(hkey: Hkey, subkey: *const u16) -> i32;
        fn RegDeleteValueW(hkey: Hkey, value_name: *const u16) -> i32;
        fn RegOpenKeyExW(
            hkey: Hkey,
            subkey: *const u16,
            options: u32,
            sam: u32,
            result: *mut Hkey,
        ) -> i32;
        fn RegCloseKey(hkey: Hkey) -> i32;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn SHChangeNotify(
            event_id: i32,
            flags: u32,
            item1: *const core::ffi::c_void,
            item2: *const core::ffi::c_void,
        );
    }

    fn to_wide(s: &str) -> Vec<u16> {
        OsStr::new(s)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    fn set_reg_sz(subkey: &str, value_name: Option<&str>, data: &str) -> Result<(), String> {
        let subkey_w = to_wide(subkey);
        let mut hkey: Hkey = 0;
        let rc = unsafe {
            RegCreateKeyExW(
                HKEY_CURRENT_USER,
                subkey_w.as_ptr(),
                0,
                ptr::null(),
                0,
                KEY_WRITE,
                ptr::null(),
                &mut hkey,
                ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("RegCreateKeyExW({}) failed (code {})", subkey, rc));
        }

        let name_w = value_name.map(to_wide);
        let name_ptr = name_w
            .as_ref()
            .map(|v| v.as_ptr())
            .unwrap_or(ptr::null());
        let data_w = to_wide(data);
        let cb_data = (data_w.len() * 2) as u32;
        let rc2 = unsafe {
            RegSetValueExW(
                hkey,
                name_ptr,
                0,
                REG_SZ,
                data_w.as_ptr() as *const u8,
                cb_data,
            )
        };
        unsafe {
            RegCloseKey(hkey);
        }
        if rc2 != 0 {
            return Err(format!("RegSetValueExW({}) failed (code {})", subkey, rc2));
        }
        Ok(())
    }

    fn delete_reg_tree(subkey: &str) {
        let subkey_w = to_wide(subkey);
        unsafe {
            let _ = RegDeleteTreeW(HKEY_CURRENT_USER, subkey_w.as_ptr());
        }
    }

    fn delete_reg_value(subkey: &str, value_name: &str) {
        let subkey_w = to_wide(subkey);
        let mut hkey: Hkey = 0;
        let rc = unsafe {
            RegOpenKeyExW(HKEY_CURRENT_USER, subkey_w.as_ptr(), 0, KEY_WRITE, &mut hkey)
        };
        if rc == 0 {
            let name_w = to_wide(value_name);
            unsafe {
                let _ = RegDeleteValueW(hkey, name_w.as_ptr());
                RegCloseKey(hkey);
            }
        }
    }

    fn notify_shell() {
        unsafe {
            SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, ptr::null(), ptr::null());
        }
    }

    fn exe_path_str() -> Result<String, String> {
        std::env::current_exe()
            .map(|p| p.to_string_lossy().to_string())
            .map_err(|e| format!("Could not resolve executable path: {}", e))
    }

    pub fn register_file_associations() -> Result<(), String> {
        let exe = exe_path_str()?;
        let cmd = format!("\"{}\" \"%1\"", exe);
        let icon = format!("\"{}\",0", exe);

        // ProgID: Flint.Image
        set_reg_sz(r"Software\Classes\Flint.Image", None, "Flint Image")?;
        set_reg_sz(r"Software\Classes\Flint.Image\DefaultIcon", None, &icon)?;
        set_reg_sz(r"Software\Classes\Flint.Image\shell\open\command", None, &cmd)?;

        // Applications\flint.exe entry for "Open with"
        set_reg_sz(
            r"Software\Classes\Applications\flint.exe",
            Some("FriendlyAppName"),
            "Flint",
        )?;
        set_reg_sz(
            r"Software\Classes\Applications\flint.exe\shell\open\command",
            None,
            &cmd,
        )?;

        // RegisteredApplications + Capabilities (makes Flint selectable in Windows Default Apps)
        set_reg_sz(
            r"Software\Flint\Capabilities",
            Some("ApplicationName"),
            "Flint",
        )?;
        set_reg_sz(
            r"Software\Flint\Capabilities",
            Some("ApplicationDescription"),
            "Fast, high-sharpness portable GPU photo browser",
        )?;
        set_reg_sz(
            r"Software\RegisteredApplications",
            Some("Flint"),
            r"Software\Flint\Capabilities",
        )?;

        for ext in super::ASSOCIABLE_EXTENSIONS {
            let dot_ext = format!(".{}", ext);
            set_reg_sz(
                r"Software\Flint\Capabilities\FileAssociations",
                Some(&dot_ext),
                "Flint.Image",
            )?;
            let open_with_key = format!(r"Software\Classes\{}\OpenWithProgids", dot_ext);
            set_reg_sz(&open_with_key, Some("Flint.Image"), "")?;
        }

        notify_shell();
        Ok(())
    }

    pub fn unregister_file_associations() -> Result<(), String> {
        delete_reg_tree(r"Software\Classes\Flint.Image");
        delete_reg_tree(r"Software\Classes\Applications\flint.exe");
        delete_reg_tree(r"Software\Flint");
        delete_reg_value(r"Software\RegisteredApplications", "Flint");
        for ext in super::ASSOCIABLE_EXTENSIONS {
            let open_with_key = format!(r"Software\Classes\.{}\OpenWithProgids", ext);
            delete_reg_value(&open_with_key, "Flint.Image");
        }
        notify_shell();
        Ok(())
    }

    pub fn register_folder_context_menu() -> Result<(), String> {
        let exe = exe_path_str()?;
        let icon = format!("\"{}\",0", exe);
        let dir_cmd = format!("\"{}\" \"%1\"", exe);
        let bg_cmd = format!("\"{}\" \"%V\"", exe);

        // Right-clicking a folder icon in Explorer
        set_reg_sz(r"Software\Classes\Directory\shell\Flint", None, "Open in Flint")?;
        set_reg_sz(r"Software\Classes\Directory\shell\Flint", Some("Icon"), &icon)?;
        set_reg_sz(r"Software\Classes\Directory\shell\Flint\command", None, &dir_cmd)?;

        // Right-clicking empty space inside an open folder in Explorer
        set_reg_sz(
            r"Software\Classes\Directory\Background\shell\Flint",
            None,
            "Open in Flint",
        )?;
        set_reg_sz(
            r"Software\Classes\Directory\Background\shell\Flint",
            Some("Icon"),
            &icon,
        )?;
        set_reg_sz(
            r"Software\Classes\Directory\Background\shell\Flint\command",
            None,
            &bg_cmd,
        )?;

        notify_shell();
        Ok(())
    }

    pub fn unregister_folder_context_menu() -> Result<(), String> {
        delete_reg_tree(r"Software\Classes\Directory\shell\Flint");
        delete_reg_tree(r"Software\Classes\Directory\Background\shell\Flint");
        notify_shell();
        Ok(())
    }

    pub fn open_windows_default_apps() {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", "ms-settings:defaultapps"])
            .spawn();
    }
}

#[cfg(not(windows))]
mod imp {
    pub fn register_file_associations() -> Result<(), String> {
        Err("Windows shell integration is only available on Windows.".to_string())
    }
    pub fn unregister_file_associations() -> Result<(), String> {
        Ok(())
    }
    pub fn register_folder_context_menu() -> Result<(), String> {
        Err("Windows shell integration is only available on Windows.".to_string())
    }
    pub fn unregister_folder_context_menu() -> Result<(), String> {
        Ok(())
    }
    pub fn open_windows_default_apps() {}
}

pub use imp::{
    open_windows_default_apps, register_file_associations, register_folder_context_menu,
    unregister_file_associations, unregister_folder_context_menu,
};

/// Silently refreshes HKCU command paths on startup so moving the portable `flint.exe`
/// to another folder or drive keeps shell integration working automatically.
pub fn refresh_paths_if_enabled(associate_files: bool, explorer_context_menu: bool) {
    if associate_files {
        let _ = register_file_associations();
    }
    if explorer_context_menu {
        let _ = register_folder_context_menu();
    }
}
