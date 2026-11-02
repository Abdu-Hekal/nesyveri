#!/bin/bash
# Install dsharp C++ compiler tool required by nnf package
# Supports Linux, macOS, and Windows (via Git Bash/WSL)

set -e

DSHARP_REPO="https://github.com/QuMuLab/dsharp.git"
ORIGINAL_DIR="$(pwd)"

# Detect operating system
OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"

echo "Detected OS: $OS ($ARCH)"

# Set platform-specific paths
case "$OS" in
    linux*)
        if [[ "$ARCH" == "x86_64" || "$ARCH" == "amd64" ]]; then
            PLATFORM="linux"
            if [ -d "/tmp" ] && [ -w "/tmp" ]; then
                DSHARP_DIR="/tmp/dsharp_build"
            else
                DSHARP_DIR="${HOME}/.dsharp_build"
            fi
            INSTALL_DIR="${HOME}/.local/bin"
        else
            echo "Error: Unsupported architecture: $ARCH"
            echo "       dsharp requires x86_64/amd64"
            exit 1
        fi
        ;;
    darwin*)
        PLATFORM="macos"
        DSHARP_DIR="${TMPDIR:-/tmp}/dsharp_build"
        INSTALL_DIR="${HOME}/.local/bin"
        ;;
    msys*|mingw*|cygwin*)
        PLATFORM="windows"
        DSHARP_DIR="${HOME}/.dsharp_build"
        INSTALL_DIR="${HOME}/.local/bin"
        echo "⚠ Windows detected. This script works best in Git Bash, WSL, or Cygwin."
        echo "   For native Windows, consider using WSL or compiling manually."
        ;;
    *)
        echo "Error: Unsupported operating system: $OS"
        echo "       Supported: Linux, macOS, Windows (Git Bash/WSL)"
        exit 1
        ;;
esac

echo "Installing dsharp compiler tool for $PLATFORM..."

# Check if dsharp is already installed
if command -v dsharp &> /dev/null; then
    echo "dsharp is already installed: $(which dsharp)"
    exit 0
fi

# Check for required build tools
if ! command -v g++ &> /dev/null && ! command -v clang++ &> /dev/null; then
    echo "Error: C++ compiler (g++ or clang++) is required but not found."
    echo "Please install a C++ compiler first."
    exit 1
fi

# Clone repository
echo "Cloning dsharp repository..."
rm -rf "$DSHARP_DIR"
git clone "$DSHARP_REPO" "$DSHARP_DIR"
cd "$DSHARP_DIR"

# Determine which Makefile to use
echo "Checking for GMP library and headers..."
HAS_GMP=false
if pkg-config --exists gmp 2>/dev/null; then
    # Check if development headers are available by trying to compile a test
    TEST_CODE='#include <gmpxx.h>\nint main(){return 0;}'
    if echo -e "$TEST_CODE" | ${CXX:-g++} -x c++ - -o /dev/null 2>/dev/null; then
        HAS_GMP=true
    fi
fi

# Try to build with GMP if available, otherwise fall back to nogmp
if [ "$HAS_GMP" = true ]; then
    echo "GMP library and headers found, using Makefile_gmp..."
    cp Makefile_gmp Makefile
else
    echo "GMP library/headers not found, using Makefile_nogmp..."
    cp Makefile_nogmp Makefile
fi

# Build dsharp
echo "Building dsharp..."
BUILD_FAILED=false
if [ -n "$CXX" ]; then
    make CXX="$CXX" || BUILD_FAILED=true
else
    make || BUILD_FAILED=true
fi

# If build failed with GMP, try without GMP
if [ "$BUILD_FAILED" = true ] && [ "$HAS_GMP" = true ]; then
    echo "Build with GMP failed, retrying with Makefile_nogmp..."
    cp Makefile_nogmp Makefile
    if [ -n "$CXX" ]; then
        make CXX="$CXX" || BUILD_FAILED=true
    else
        make || BUILD_FAILED=true
    fi
fi

if [ "$BUILD_FAILED" = true ]; then
    echo "Error: Failed to build dsharp"
    exit 1
fi

# Create install directory if it doesn't exist
mkdir -p "$INSTALL_DIR"

# Install dsharp
echo "Installing dsharp to $INSTALL_DIR..."
cp dsharp "$INSTALL_DIR/"
chmod +x "$INSTALL_DIR/dsharp"

# Change to a safe directory before cleaning up (in case we're still in build dir)
cd "$ORIGINAL_DIR" 2>/dev/null || cd /tmp

# Clean up build directory
rm -rf "$DSHARP_DIR"

# Check if install directory is in PATH and set up shell config
SHELL_CONFIG=""
if [ -f ~/.zshrc ]; then
    SHELL_CONFIG="$HOME/.zshrc"
elif [ -f ~/.bashrc ]; then
    SHELL_CONFIG="$HOME/.bashrc"
elif [ -f ~/.bash_profile ]; then
    SHELL_CONFIG="$HOME/.bash_profile"
fi

if [[ ":$PATH:" != *":$INSTALL_DIR:"* ]]; then
    echo ""
    echo "Warning: $INSTALL_DIR is not in your PATH."
    if [ -n "$SHELL_CONFIG" ]; then
        if ! grep -q "$INSTALL_DIR" "$SHELL_CONFIG" 2>/dev/null; then
            {
                echo ""
                echo "# dsharp compiler"
                echo "export PATH=\"\$HOME/.local/bin:\$PATH\""
            } >> "$SHELL_CONFIG"
            echo "✓ Added PATH configuration to $SHELL_CONFIG"
        fi
        echo "Add the following line to your $SHELL_CONFIG (if not already added):"
        echo "  export PATH=\"\$HOME/.local/bin:\$PATH\""
    else
        echo "Please add the following line to your shell configuration file:"
        echo "  export PATH=\"\$HOME/.local/bin:\$PATH\""
    fi
    echo ""
    echo "Then run: source $SHELL_CONFIG  (or start a new terminal session)"
    echo ""
    # Add to PATH for current session
    export PATH="$INSTALL_DIR:$PATH"
fi

# Verify installation
if [ -f "$INSTALL_DIR/dsharp" ] && [ -x "$INSTALL_DIR/dsharp" ]; then
    echo "✓ dsharp successfully installed at $INSTALL_DIR/dsharp"
    if command -v dsharp &> /dev/null; then
        echo "✓ dsharp is available in PATH"
    else
        echo "  (Note: Make sure $INSTALL_DIR is in your PATH)"
    fi
else
    echo "Error: dsharp installation failed - executable not found at $INSTALL_DIR/dsharp"
    exit 1
fi

