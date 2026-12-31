# Packaging

This directory has packaging manifests for Tubali. Each is a starting point; the sha256 checksums and version numbers need updating when a new release ships.

## Arch Linux (AUR)

`PKGBUILD` installs the pre-built binary from the GitHub release. To use it:

```sh
# With an AUR helper:
yay -S tubali-bin

# Or manually:
git clone https://aur.archlinux.org/tubali-bin.git
cd tubali-bin
# Copy deploy/packaging/PKGBUILD here, update checksums (makepkg -g >> PKGBUILD), then:
makepkg -si
```

When bumping the version: update `pkgver` and run `makepkg -g >> PKGBUILD` to fill in the real sha256 sums (replace the `'SKIP'` placeholders).

## Nix

`flake.nix` installs the pre-built binary from the GitHub release on `x86_64-linux` and `aarch64-linux`.

```sh
# Try it without installing:
nix run github:mudbase/tubali -- --help

# Or add it to your flake inputs and reference packages.tubali.
```

Before using: replace `pkgs.lib.fakeSha256` in `sha256Map` with the real hashes from `nix-prefetch-url --unpack <url>`.

The flake is in `deploy/packaging/flake.nix`. To publish it at the repo root, copy or symlink it there and add `flake.lock` to `.gitignore`.

## Debian / Ubuntu (.deb)

A `.deb` can be built in the release workflow by adding a job after the Linux builds. A minimal `control` file:

```
Package: tubali
Version: 0.2.2
Architecture: amd64
Maintainer: Mudbase Inc <hello@mudbase.dev>
Depends: libc6 (>= 2.28)
Description: Run mixture-of-experts LLMs on ordinary CPU servers
 Tubali serves an OpenAI-compatible API for mixture-of-experts models,
 streaming expert weights from the SSD on demand, within a hard memory limit.
```

Build steps (in a GitHub Actions job after the existing `build-linux-x86_64` and `build-linux-aarch64` jobs):

```sh
# For x86_64:
mkdir -p deb/DEBIAN deb/usr/bin deb/usr/share/doc/tubali
cp tubali-x86_64-linux/tubali deb/usr/bin/tubali
chmod 755 deb/usr/bin/tubali
cp control-amd64 deb/DEBIAN/control
dpkg-deb --build deb tubali_0.2.2_amd64.deb
```

The same pattern applies to `aarch64` with `Architecture: arm64`. The `.deb` can then be attached to the release alongside the tarballs.
