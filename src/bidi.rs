use std::sync::Arc;

use eframe::egui;
use unicode_bidi::BidiInfo;

/// Load a native OS Unicode font (supporting Hebrew, Arabic, Cyrillic, etc.) into `egui`
/// so non-Latin folder and file names never render as missing-glyph rectangles (`□□□`).
pub fn install_system_fonts(ctx: &egui::Context) {
    let candidates: &[&str] = &[
        #[cfg(target_os = "windows")]
        "C:\\Windows\\Fonts\\segoeui.ttf",
        #[cfg(target_os = "windows")]
        "C:\\Windows\\Fonts\\arial.ttf",
        #[cfg(target_os = "windows")]
        "C:\\Windows\\Fonts\\tahoma.ttf",
        #[cfg(target_os = "macos")]
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        #[cfg(target_os = "linux")]
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        #[cfg(target_os = "linux")]
        "/usr/share/fonts/truetype/noto/NotoSansHebrew-Regular.ttf",
    ];

    for path in candidates {
        if let Ok(font_bytes) = std::fs::read(path) {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert(
                "system_unicode".to_owned(),
                Arc::new(egui::FontData::from_owned(font_bytes)),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .push("system_unicode".to_owned());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .push("system_unicode".to_owned());
            ctx.set_fonts(fonts);
            return;
        }
    }
}

/// Convert logical Unicode text (including Hebrew / mixed Hebrew+English/numbers) into
/// visual left-to-right display order for `egui`.
pub fn visual_text(input: &str) -> String {
    if input.is_ascii() {
        return input.to_owned();
    }

    let bidi_info = BidiInfo::new(input, None);
    let mut out = String::with_capacity(input.len());

    for para in &bidi_info.paragraphs {
        let line = para.range.clone();
        let (levels, runs) = bidi_info.visual_runs(para, line);
        for run in runs {
            let slice = &input[run.clone()];
            if levels[run.start].is_rtl() {
                for ch in slice.chars().rev() {
                    out.push(mirror_bracket(ch));
                }
            } else {
                out.push_str(slice);
            }
        }
    }

    out
}

fn mirror_bracket(ch: char) -> char {
    match ch {
        '(' => ')',
        ')' => '(',
        '[' => ']',
        ']' => '[',
        '{' => '}',
        '}' => '{',
        '<' => '>',
        '>' => '<',
        other => other,
    }
}
