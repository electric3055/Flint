fn main() {
    #[cfg(windows)]
    {
        let mut res = winres::WindowsResource::new();
        res.set_icon("assets/flint.ico");
        res.set("ProductName", "Flint");
        res.set("FileDescription", "Flint — Fast GPU Photo Browser");
        if let Err(e) = res.compile() {
            eprintln!("cargo:warning=winres icon embedding failed: {}", e);
        }
    }
}
