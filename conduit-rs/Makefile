.PHONY: all clean build test example

# Default target
all: build test

# Build the Rust library
build:
	cargo build --release

# Run tests
test:
	cargo test

# Run the example
example: build
	cargo run --example test_app_lifecycle

# Clean build artifacts
clean:
	cargo clean

# Install dependencies (for development)
install-deps:
	cargo install cargo-watch

# Development with auto-rebuild
dev:
	cargo watch -x build -x test

# Build for different targets
build-linux:
	cargo build --release --target x86_64-unknown-linux-gnu

build-macos:
	cargo build --release --target x86_64-apple-darwin

build-windows:
	cargo build --release --target x86_64-pc-windows-msvc

# Documentation
doc:
	cargo doc --open

# Check code quality
check:
	cargo check
	cargo clippy
	cargo fmt --check

# Publish to crates.io (when ready)
publish:
	cargo publish
