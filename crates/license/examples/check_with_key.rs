//! Checks a licence file against one public key given on the command line, for testing the
//! licence shop's files before its key is built into tubali.
//!   cargo run -p tubali-license --example check_with_key -- tubali.lic KID PUBLIC_KEY_BASE64
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 4 {
        eprintln!("usage: check_with_key FILE KID PUBLIC_KEY_BASE64");
        std::process::exit(2);
    }
    let text = std::fs::read_to_string(&a[1]).expect("read file");
    match tubali_license::verify_with(&text, &[(a[2].as_str(), a[3].as_str())], tubali_license::now()) {
        Ok(l) => println!("ok: {}", l.summary()),
        Err(e) => {
            println!("refused: {e}");
            std::process::exit(1);
        }
    }
}
