{
  description = "Shakkei remote Linux GUI application streamer";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";
    crane.url = "github:ipetkov/crane";
  };

  outputs =
    {
      self,
      nixpkgs,
      crane,
    }:
    let
      supportedSystems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = nixpkgs.lib.genAttrs supportedSystems;

      mkCommonArgs =
        {
          pkgs,
          pname,
          cargoExtraArgs,
          buildInputs,
          nativeBuildInputs ? [ ],
        }:
        let
          lib = pkgs.lib;
          craneLib = crane.mkLib pkgs;
          buildPkgs = pkgs.buildPackages;
          isCross = pkgs.stdenv.buildPlatform != pkgs.stdenv.hostPlatform;
          targetTriple = pkgs.stdenv.hostPlatform.rust.rustcTarget;
          targetEnv = lib.toUpper (builtins.replaceStrings [ "-" ] [ "_" ] targetTriple);
          ccEnv = builtins.replaceStrings [ "-" ] [ "_" ] targetTriple;
        in
        {
          inherit
            pname
            buildInputs
            cargoExtraArgs
            ;
          version = "0.1.0";
          # Only include Rust/Cargo inputs (not README.md, etc.,
          # which crane's cleanCargoSource keeps because of its *.toml match).
          src = lib.fileset.toSource {
            root = ./.;
            fileset = lib.fileset.unions [
              ./Cargo.toml
              ./Cargo.lock
              ./crates
            ];
          };
          strictDeps = true;

          # opusic-sys invokes cmake from build.rs; prevent stdenv's cmake hook
          # from replacing Cargo's configure/build phases.
          dontUseCmakeConfigure = true;

          nativeBuildInputs = [
            buildPkgs.cmake
            buildPkgs.pkg-config
          ]
          ++ nativeBuildInputs;

          LIBCLANG_PATH = "${buildPkgs.llvmPackages.libclang.lib}/lib";
          # Ensure host-side build scripts and proc-macros still compile for the build machine.
          HOST_CC = "${buildPkgs.stdenv.cc}/bin/cc";

          # Pass target libc and pkg-config include paths to bindgen (pipewire-sys/libspa-sys)
          # so libclang can find inttypes.h and target headers on both native and cross builds.
          preConfigure = ''
            bindgen_flags=("-isystem" "${pkgs.stdenv.cc.libc.dev}/include")
            ${lib.optionalString isCross ''bindgen_flags+=("--target=${pkgs.stdenv.hostPlatform.config}")''}
            read -r -a cflags <<< "$NIX_CFLAGS_COMPILE"
            i=0
            while (( i < ''${#cflags[@]} )); do
              case "''${cflags[i]}" in
                -isystem|-I|-idirafter)
                  bindgen_flags+=("''${cflags[i]}" "''${cflags[i+1]}")
                  (( i += 2 ))
                  ;;
                -I*)
                  bindgen_flags+=("''${cflags[i]}")
                  (( i += 1 ))
                  ;;
                *)
                  (( i += 1 ))
                  ;;
              esac
            done
            export BINDGEN_EXTRA_CLANG_ARGS="''${bindgen_flags[*]}"
          '';
        }
        // lib.optionalAttrs isCross {
          CARGO_BUILD_TARGET = targetTriple;
          "CARGO_TARGET_${targetEnv}_LINKER" = "${pkgs.stdenv.cc.targetPrefix}gcc";
          "CC_${ccEnv}" = "${pkgs.stdenv.cc.targetPrefix}gcc";
          "CXX_${ccEnv}" = "${pkgs.stdenv.cc.targetPrefix}g++";
          "AR_${ccEnv}" = "${pkgs.stdenv.cc.targetPrefix}ar";
          PKG_CONFIG_ALLOW_CROSS = "1";
        };

      mkShakkeiClient =
        pkgs:
        let
          lib = pkgs.lib;
          craneLib = crane.mkLib pkgs;
          buildPkgs = pkgs.buildPackages;
          isCross = pkgs.stdenv.buildPlatform != pkgs.stdenv.hostPlatform;

          commonArgs = mkCommonArgs {
            inherit pkgs;
            pname = "shakkei-client";
            cargoExtraArgs = "-p shakkei-client --locked";
            nativeBuildInputs = [ buildPkgs.wrapGAppsHook4 ];
            buildInputs = [
              pkgs.ffmpeg-headless
              pkgs.glib
              pkgs.gtk4
              pkgs.libxkbcommon
              pkgs.pipewire
              pkgs.wayland
              pkgs.x264
            ];
          };

          cargoArtifacts = craneLib.buildDepsOnly (
            commonArgs
            // {
              # Only compile dependencies for this step; skip installing desktop assets.
              doCheck = false;
            }
          );
        in
        craneLib.buildPackage (
          commonArgs
          // {
            inherit cargoArtifacts;
            doCheck = !isCross;

            postInstall = ''
              install -Dm644 ${./packaging/io.github.unacowa.Shakkei.svg} \
                $out/share/icons/hicolor/scalable/apps/io.github.unacowa.Shakkei.svg
            '';

            meta = with lib; {
              description = "Rootless low-latency remote Linux GUI application streamer (client)";
              license = with licenses; [
                mit
                asl20
                gpl2Plus # x264
              ];
              mainProgram = "shakkei-client";
              platforms = supportedSystems;
            };
          }
        );

      mkShakkeiServer =
        pkgs:
        let
          lib = pkgs.lib;
          craneLib = crane.mkLib pkgs;
          buildPkgs = pkgs.buildPackages;

          gpuLibs = [
            pkgs.libglvnd
            pkgs.vulkan-loader
            pkgs.libgbm
            pkgs.libdrm
            pkgs.mesa
          ];

          commonArgs = mkCommonArgs {
            inherit pkgs;
            pname = "shakkei-server";
            cargoExtraArgs = "-p shakkei-server --locked";
            buildInputs = [
              pkgs.ffmpeg-headless
              pkgs.libxkbcommon
              pkgs.pipewire
              pkgs.wayland
              pkgs.x264
            ];
          };

          cargoArtifacts = craneLib.buildDepsOnly (
            commonArgs
            // {
              doCheck = false;
            }
          );
        in
        craneLib.buildPackage (
          commonArgs
          // {
            inherit cargoArtifacts;
            nativeBuildInputs = commonArgs.nativeBuildInputs ++ [
              buildPkgs.makeWrapper
              buildPkgs.patchelf
            ];
            # Server tests spawn isolated PipeWire/WirePlumber/Xwayland daemons;
            # run them via CI / `nix develop` rather than inside the build sandbox.
            doCheck = false;

            # Give shakkei-server Nix's EGL/Vulkan/Mesa drivers via RUNPATH (never
            # LD_LIBRARY_PATH, so child host apps keep their native libc/GPU libs).
            # On non-NixOS hosts, also point EGL/Vulkan/DRI driver discovery at Nix's
            # Mesa and record only the vars we injected in SHAKKEI_WRAPPER_UNSET_ENV so
            # session.rs strips them before spawning Xwayland or host apps.
            postFixup = ''
              patchelf --add-rpath "${lib.makeLibraryPath gpuLibs}" "$out/bin/shakkei-server"
              icd_files="$(printf '%s\n' ${pkgs.mesa}/share/vulkan/icd.d/*.json | paste -sd: -)"
              wrapProgram "$out/bin/shakkei-server" --run "
                if [ ! -d /run/opengl-driver/share/vulkan/icd.d ]; then
                  _shakkei_unset=\"\"
                  if [ -z \"\''${__EGL_VENDOR_LIBRARY_DIRS:-}\" ]; then
                    export __EGL_VENDOR_LIBRARY_DIRS=\"${pkgs.mesa}/share/glvnd/egl_vendor.d\"
                    _shakkei_unset=\"\''${_shakkei_unset}__EGL_VENDOR_LIBRARY_DIRS,\"
                  fi
                  if [ -z \"\''${VK_DRIVER_FILES:-}\" ] && [ -z \"\''${VK_ICD_FILENAMES:-}\" ]; then
                    export VK_DRIVER_FILES=\"$icd_files\"
                    _shakkei_unset=\"\''${_shakkei_unset}VK_DRIVER_FILES,\"
                  fi
                  if [ -z \"\''${LIBGL_DRIVERS_PATH:-}\" ]; then
                    export LIBGL_DRIVERS_PATH=\"${pkgs.mesa}/lib/dri\"
                    _shakkei_unset=\"\''${_shakkei_unset}LIBGL_DRIVERS_PATH,\"
                  fi
                  if [ -n \"\$_shakkei_unset\" ]; then
                    export SHAKKEI_WRAPPER_UNSET_ENV=\"\''${SHAKKEI_WRAPPER_UNSET_ENV:+\$SHAKKEI_WRAPPER_UNSET_ENV,}\''${_shakkei_unset%,}\"
                  fi
                  unset _shakkei_unset
                fi
              "
            '';

            meta = with lib; {
              description = "Rootless low-latency remote Linux GUI application streamer (server)";
              license = with licenses; [
                mit
                asl20
                gpl2Plus # x264
              ];
              mainProgram = "shakkei-server";
              platforms = supportedSystems;
            };
          }
        );
    in
    {
      packages = forAllSystems (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
          shakkei-client = mkShakkeiClient pkgs;
          shakkei-server = mkShakkeiServer pkgs;
        in
        {
          default = shakkei-client;
          inherit
            shakkei-client
            shakkei-server
            ;
        }
        // nixpkgs.lib.optionalAttrs (system == "x86_64-linux") {
          shakkei-client-aarch64 = mkShakkeiClient pkgs.pkgsCross.aarch64-multiplatform;
          shakkei-server-aarch64 = mkShakkeiServer pkgs.pkgsCross.aarch64-multiplatform;
        }
      );

      devShells = forAllSystems (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
          client = self.packages.${system}.shakkei-client;
          server = self.packages.${system}.shakkei-server;
        in
        {
          default = pkgs.mkShell {
            inputsFrom = [
              client
              server
            ];
            nativeBuildInputs = with pkgs; [
              cargo
              clippy
              rustc
              rustfmt
            ];
            LIBCLANG_PATH = "${pkgs.llvmPackages.libclang.lib}/lib";
            dontUseCmakeConfigure = true;
          };
        }
      );
    };
}
