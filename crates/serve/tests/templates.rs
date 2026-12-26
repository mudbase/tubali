//! Render the real chat templates collected in llama.cpp's repository.
//! Set TUBALI_TEMPLATE_DIR, or keep llama.cpp checked out next to this repository.

use tubali_serve::chat::{ChatTemplate, Content, Message};

fn msg(role: &str, text: &str) -> Message {
    Message { role: role.into(), content: Content::Text(text.into()), ..Default::default() }
}

#[test]
fn real_templates_render() {
    let dir = std::env::var("TUBALI_TEMPLATE_DIR")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../../refs/llama.cpp/models/templates").into());
    let Ok(rd) = std::fs::read_dir(&dir) else {
        eprintln!("skipping: no templates at {dir}");
        return;
    };
    let mut paths: Vec<_> =
        rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().map_or(false, |x| x == "jinja")).collect();
    paths.sort();
    let convo =
        [msg("system", "You are terse."), msg("user", "Hi"), msg("assistant", "Hello."), msg("user", "Name a fruit.")];
    let mut failed = Vec::new();
    for p in &paths {
        let src = std::fs::read_to_string(p).unwrap();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let r = ChatTemplate::new(Some(&src), "<s>", "</s>").and_then(|t| t.render(&convo, true));
        match r {
            Ok(text) if !text.contains("Name a fruit.") => failed.push(format!("{name}: the last message is missing")),
            Ok(_) => {}
            Err(e) => failed.push(format!("{name}: {}", e.lines().next().unwrap_or(""))),
        }
    }
    eprintln!("{} templates, {} failed", paths.len(), failed.len());
    for f in &failed {
        eprintln!("  {f}");
    }
    let must = [
        "Qwen-Qwen3-0.6B",
        "meta-llama-Llama-3.1-8B-Instruct",
        "deepseek-ai-DeepSeek-V3.1",
        "mistralai-Mistral-Nemo-Instruct-2407",
        "ibm-granite-granite-3.3-2B-Instruct",
        "openai-gpt-oss-120b",
        "microsoft-Phi-3.5-mini-instruct",
    ];
    for m in must {
        assert!(!failed.iter().any(|f| f.starts_with(m)), "{m} must render");
    }
}
