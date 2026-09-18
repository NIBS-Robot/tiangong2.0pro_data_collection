let
  pkgs = import <nixpkgs> {};
in pkgs.mkShell {
  buildInputs = (with pkgs; [
# C++
    cmake
      ninja
      glib

# rust
      clang
      llvmPackages.bintools
      rustup
      rust-analyzer-unwrapped
      openssl
      openssl.dev
      pkg-config
      zlib
      cacert  # For SSL/TLS certificates
  ]);
  shellHook = ''
    export PKG_CONFIG_PATH="${pkgs.openssl.dev}/lib/pkgconfig";
    export OPENSSL_DIR="${pkgs.openssl.dev}";
    export OPENSSL_LIB_DIR="${pkgs.openssl.out}/lib";
    export OPENSSL_INCLUDE_DIR="${pkgs.openssl.dev}/include";
  '';
  runScript = "zsh";
}
