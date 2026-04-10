# Build and install claude-history-search

# Build release binary
build:
    cargo build --release

# Build and install to ~/.local/bin
install: build
    cp target/release/claude-history-search ~/.local/bin/
    @echo "Installed to ~/.local/bin/claude-history-search"

# Run all tests
test:
    cargo test

# Build the search index (requires Ollama running with nomic-embed-text)
index:
    cargo run -- index

# Show index status
status:
    cargo run -- status
