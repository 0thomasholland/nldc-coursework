{
  description = "Development environment for nldc-coursework";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      systems = [
        "aarch64-darwin"
        "x86_64-darwin"
        "x86_64-linux"
        "aarch64-linux"
      ];
      forEachSystem = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      # Julia 1.13 (the version in code/Manifest.toml) for the code, and TeX Live
      # with latexmk for the report. Git LFS fetches the data and figures. The
      # Julia packages come from the Manifest.
      devShells = forEachSystem (pkgs: {
        default = pkgs.mkShell {
          packages = with pkgs; [
            git
            git-lfs
            julia_113-bin
            texliveFull
          ];
        };
      });
    };
}
