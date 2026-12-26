//! Tokenizes llama.cpp's reference vocabulary tests (`models/ggml-vocab-*.gguf` with their
//! `.inp` and `.out` files) and compares with llama.cpp's answers.
//!
//! Needs a llama.cpp checkout: set LLAMA_CPP to its path (default `../refs/llama.cpp`
//! next to this repository). With no checkout the test does nothing.

use std::path::PathBuf;

const SEP: &str = "\n__ggml_vocab_test__\n";

fn llama_cpp() -> Option<PathBuf> {
    let p = match std::env::var("LLAMA_CPP") {
        Ok(p) => PathBuf::from(p),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../refs/llama.cpp"),
    };
    p.join("models").is_dir().then_some(p)
}

#[test]
fn reference_vocab_tests() {
    let Some(root) = llama_cpp() else {
        eprintln!("no llama.cpp checkout; skipped");
        return;
    };
    let mut names: Vec<PathBuf> = std::fs::read_dir(root.join("models"))
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
        .filter(|p| p.with_extension("gguf.inp").exists() && p.with_extension("gguf.out").exists())
        .collect();
    names.sort();
    let mut failed = Vec::new();
    for p in names {
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let tok = match tubali_tokenizer::from_file(&p) {
            Ok(t) => t,
            Err(e) => {
                println!("{name}: not supported ({e})");
                continue;
            }
        };
        let inp = std::fs::read_to_string(p.with_extension("gguf.inp")).unwrap();
        let out = std::fs::read_to_string(p.with_extension("gguf.out")).unwrap();
        // like llama.cpp's reader: a separator at the very end starts no further test
        let texts: Vec<&str> = inp.strip_suffix(SEP).unwrap_or(&inp).split(SEP).collect();
        let want: Vec<&str> = out.lines().collect();
        assert_eq!(texts.len(), want.len(), "{name}: test files disagree");
        let mut bad = 0;
        for (t, w) in texts.iter().zip(&want) {
            let got: Vec<String> = tok.encode(t, false, false).iter().map(|x| x.to_string()).collect();
            let want: Vec<String> = w.split_whitespace().map(String::from).collect();
            if got != want {
                if bad < 3 {
                    println!("{name}: {t:?}\n  tubali    {got:?}\n  llama.cpp {want:?}");
                }
                bad += 1;
            }
        }
        println!("{name}: {} of {} match", texts.len() - bad, texts.len());
        if bad > 0 {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "tokenization differs for {failed:?}");
}
