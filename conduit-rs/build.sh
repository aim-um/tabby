#!/bin/bash

set -e

echo "Building Rust Conduit Library..."

# Check if Rust is installed
if ! command -v cargo &> /dev/null; then
    echo "Error: Rust is not installed. Please install Rust from https://rustup.rs/"
    exit 1
fi

# Check if protobuf files exist
if [ ! -f "protos/aim/protos/aimd.proto" ]; then
    echo "Error: protos/aim/protos/aimd.proto not found. Please ensure the protobuf files are in place."
    exit 1
fi

# Build the Rust library
echo "Building Rust library..."
cargo build --release

if [ $? -eq 0 ]; then
    echo "✅ Rust library built successfully"
else
    echo "❌ Failed to build Rust library"
    exit 1
fi

# Run tests
echo "Running tests..."
cargo test

if [ $? -eq 0 ]; then
    echo "✅ Tests passed"
else
    echo "❌ Tests failed"
    exit 1
fi

# Try to run the example (may fail if AIM services aren't running)
echo "Building example..."
cargo build --example test_app_lifecycle

if [ $? -eq 0 ]; then
    echo "✅ Example built successfully"
    echo ""
    echo "To run the example (requires AIM services running):"
    echo "  cargo run --example test_app_lifecycle"
else
    echo "⚠️  Example build failed (this is expected if dependencies aren't available)"
fi

echo ""
echo "🎉 Build completed successfully!"
echo ""
echo "Library files:"
echo "  - Rust library: target/release/libconduit_rs.rlib"
echo ""
echo "To use with Tabby:"
echo "  1. Add to Cargo.toml: conduit-rs = { path = \"./conduit-rs\" }"
echo "  2. Import: use conduit_rs::{Conduit, SamplingParams, SessionHintsConfig};"
echo "  3. See README.md for detailed usage examples"
echo ""
echo "To run the example (requires AIM services running):"
echo "  cargo run --example test_app_lifecycle"
