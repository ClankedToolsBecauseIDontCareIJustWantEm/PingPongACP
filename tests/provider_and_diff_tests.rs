use std::process::Command;

use pingpong_acp::config::{AgentConfig, ProviderKind, ReviewRoundLimit};
use pingpong_acp::diff::WorkspaceBaseline;
use tempfile::TempDir;

#[tokio::test]
async fn diff_collector_tracks_non_git_workspace_add_modify_delete() {
    let dir = TempDir::new().unwrap();
    std::fs::write(dir.path().join("keep.txt"), "line1\nline2\n").unwrap();
    std::fs::write(dir.path().join("remove.txt"), "bye\n").unwrap();

    let baseline = WorkspaceBaseline::capture(dir.path()).await;
    assert!(!baseline.is_git_repo);

    // Apply edits
    std::fs::write(dir.path().join("keep.txt"), "line1\nline2-edited\n").unwrap();
    std::fs::remove_file(dir.path().join("remove.txt")).unwrap();
    std::fs::write(dir.path().join("added.rs"), "pub fn hi() {}\n").unwrap();

    let diff = baseline.collect_diff().await;
    assert!(diff.has_workspace_changes);
    assert_eq!(diff.changed_files, vec!["added.rs", "keep.txt", "remove.txt"]);
    assert!(diff.unified_diff.contains("+pub fn hi() {}"));
    assert!(diff.unified_diff.contains("-line2"));
    assert!(diff.unified_diff.contains("+line2-edited"));
    assert!(diff.unified_diff.contains("-bye"));
}

#[tokio::test]
async fn diff_collector_tracks_git_repo_and_untracked_files() {
    let dir = TempDir::new().unwrap();
    let run_git = |args: &[&str]| {
        let status = Command::new("git")
            .args(args)
            .current_dir(dir.path())
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .status()
            .expect("git must be installed");
        assert!(status.success(), "git {args:?} failed");
    };

    run_git(&["init", "-q"]);
    std::fs::write(dir.path().join("main.rs"), "fn main() { println!(\"v1\"); }\n").unwrap();
    run_git(&["add", "main.rs"]);
    run_git(&["commit", "-q", "-m", "initial"]);

    let baseline = WorkspaceBaseline::capture(dir.path()).await;
    assert!(baseline.is_git_repo);

    // Modify tracked file and create untracked file
    std::fs::write(dir.path().join("main.rs"), "fn main() { println!(\"v2\"); }\n").unwrap();
    std::fs::write(dir.path().join("helper.rs"), "pub fn helper() -> i32 { 7 }\n").unwrap();

    let diff = baseline.collect_diff().await;
    assert!(diff.is_git_repo);
    assert!(diff.has_workspace_changes);
    assert!(diff.changed_files.contains(&"main.rs".to_string()));
    assert!(diff.changed_files.contains(&"helper.rs".to_string()));

    let rendered = diff.format_for_reviewer();
    assert!(rendered.contains("git status --short"));
    assert!(rendered.contains("println!(\"v2\")"));
    assert!(rendered.contains("pub fn helper()"));
}

#[tokio::test]
async fn diff_collector_tracks_multi_root_workspaces() {
    let root_a = TempDir::new().unwrap();
    let root_b = TempDir::new().unwrap();
    std::fs::write(root_a.path().join("a.txt"), "old a\n").unwrap();
    std::fs::write(root_b.path().join("b.txt"), "old b\n").unwrap();

    let baseline =
        WorkspaceBaseline::capture_roots(root_a.path(), &[root_b.path().to_path_buf()]).await;

    std::fs::write(root_a.path().join("a.txt"), "new a\n").unwrap();
    std::fs::write(root_b.path().join("b.txt"), "new b\n").unwrap();

    let diff = baseline.collect_diff().await;
    assert!(diff.has_workspace_changes);
    assert_eq!(diff.changed_files.len(), 2);
    assert!(diff.unified_diff.contains("+new a"));
    assert!(diff.unified_diff.contains("+new b"));
}

#[test]
fn config_provider_inference_and_model_switching() {
    assert_eq!(
        ProviderKind::infer_from_model("gemini-4-neon"),
        ProviderKind::Google
    );
    assert_eq!(
        ProviderKind::infer_from_model("gpt-6.3-astra"),
        ProviderKind::OpenAi
    );
    assert_eq!(
        ProviderKind::infer_from_model("claude-sonnet-4-6"),
        ProviderKind::Anthropic
    );
    assert_eq!(
        ProviderKind::infer_from_model("mock-impl"),
        ProviderKind::Mock
    );

    let mut cfg = AgentConfig::default();
    cfg.set_implementer_model("claude-opus-4-6".to_string());
    assert_eq!(cfg.implementer.provider, ProviderKind::Anthropic);
    assert_eq!(cfg.implementer.model, "claude-opus-4-6");

    // OpenAI-compatible gateway keeps its gateway provider when switching models
    cfg.reviewer.provider = ProviderKind::OpenAiCompatible;
    cfg.set_reviewer_model("gemini-4-neon".to_string());
    assert_eq!(cfg.reviewer.provider, ProviderKind::OpenAiCompatible);

    assert_eq!(ReviewRoundLimit::parse("0"), Some(ReviewRoundLimit::Unlimited));
    assert_eq!(
        ReviewRoundLimit::parse("unlimited"),
        Some(ReviewRoundLimit::Unlimited)
    );
    assert_eq!(
        ReviewRoundLimit::parse("forever"),
        Some(ReviewRoundLimit::Continuous)
    );
    assert_eq!(
        ReviewRoundLimit::parse("continuous"),
        Some(ReviewRoundLimit::Continuous)
    );
    assert_eq!(ReviewRoundLimit::parse("12"), Some(ReviewRoundLimit::Finite(12)));
    assert_eq!(ReviewRoundLimit::parse("bogus"), None);
}
