//! Built-in reply formats, one JSON file per model family.

tessera_chat::reply_format!("deepseek", include_str!("../deepseek.json"));
tessera_chat::reply_format!("gemma4", include_str!("../gemma4.json"));
tessera_chat::reply_format!("glm53", include_str!("../glm53.json"));
tessera_chat::reply_format!("granite", include_str!("../granite.json"));
tessera_chat::reply_format!("hy4", include_str!("../hy4.json"));
tessera_chat::reply_format!("inkling2", include_str!("../inkling2.json"));
tessera_chat::reply_format!("qwen3", include_str!("../qwen3.json"));
tessera_chat::reply_format!("qwen35", include_str!("../qwen35.json"));
tessera_chat::reply_format!("smollm2", include_str!("../smollm2.json"));
