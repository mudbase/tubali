{
  description = "Run mixture-of-experts LLMs on ordinary CPU servers within a hard memory limit";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachSystem [ "x86_64-linux" "aarch64-linux" ] (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        version = "0.2.2";

        # Map Nix system strings to the release tarball arch labels.
        archMap = {
          x86_64-linux = "x86_64";
          aarch64-linux = "aarch64";
        };
        arch = archMap.${system};

        # Update these hashes when bumping version.
        # Run: nix-prefetch-url --unpack <url>
        sha256Map = {
          x86_64 = pkgs.lib.fakeSha256;
          aarch64 = pkgs.lib.fakeSha256;
        };
      in
      {
        packages.tubali = pkgs.stdenvNoCC.mkDerivation {
          pname = "tubali";
          inherit version;

          src = pkgs.fetchurl {
            url = "https://github.com/mudbase/tubali/releases/download/v${version}/tubali-${arch}-linux.tar.gz";
            sha256 = sha256Map.${arch};
          };

          dontUnpack = false;
          dontBuild = true;

          installPhase = ''
            runHook preInstall
            install -Dm755 tubali/tubali $out/bin/tubali
            install -Dm644 tubali/LICENSE $out/share/licenses/tubali/LICENSE
            install -Dm644 tubali/THIRD_PARTY_NOTICES.md $out/share/licenses/tubali/THIRD_PARTY_NOTICES.md
            install -Dm644 tubali/README.md $out/share/doc/tubali/README.md
            runHook postInstall
          '';

          meta = with pkgs.lib; {
            description = "Run mixture-of-experts LLMs on ordinary CPU servers within a hard memory limit";
            homepage = "https://github.com/mudbase/tubali";
            license = licenses.asl20;
            maintainers = [ ];
            platforms = [ "x86_64-linux" "aarch64-linux" ];
          };
        };

        packages.default = self.packages.${system}.tubali;

        apps.tubali = flake-utils.lib.mkApp {
          drv = self.packages.${system}.tubali;
          name = "tubali";
        };

        apps.default = self.apps.${system}.tubali;
      }
    );
}
