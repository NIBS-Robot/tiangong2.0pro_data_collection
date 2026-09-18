{
      description = "Python development environment";
      outputs = { self, nixpkgs }:
      let
        system = "x86_64-linux";
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };
        overrides = (builtins.fromTOML (builtins.readFile ./rusttoolchain.toml));
        libPath = with pkgs; lib.makeLibraryPath [
          # load external libraries that you need in your rust project here
        ];
      in {
        devShells.${system}.default = (pkgs.buildFHSEnv {
          name = "nvidia-fuck-you";
          targetPkgs = pkgs: (with pkgs; [
            linuxHeaders
            # linuxPackages.nvidia_x11
            libGLU libGL
            xorg.libXi xorg.libXmu freeglut
            xorg.libXext xorg.libX11 xorg.libXv xorg.libXrandr zlib
            ncurses5 stdenv.cc binutils
            ffmpeg

            # C++
            cmake
            ninja
            glib

            # I daily drive the fish shell
            # you can remove this, the default is bash
            zsh

            # Micromamba does the real legwork
            micromamba
            uv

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

            # python
            portaudio
          ]);

          profile = ''
              export LD_LIBRARY_PATH="${pkgs.openssl.out}/lib:${pkgs.glib.out}/lib:$LD_LIBRARY_PATH"
              export CUDA_PATH="${pkgs.cudatoolkit}"
              export EXTRA_LDFLAGS="-L/lib"
              export EXTRA_CCFLAGS="-I/usr/include"
              export PKG_CONFIG_PATH="${pkgs.openssl.dev}/lib/pkgconfig";
              export OPENSSL_DIR="${pkgs.openssl.dev}";
              export OPENSSL_LIB_DIR="${pkgs.openssl.out}/lib";
              export OPENSSL_INCLUDE_DIR="${pkgs.openssl.dev}/include";
          '';

          # again, you can remove this if you like bash
          runScript = "zsh";
        }).env;
      };
  }
