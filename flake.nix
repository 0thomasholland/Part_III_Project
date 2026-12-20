{
  description = "Development environment for Part_III_Project";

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
      # uv for Python, GMT for pygmt to load, and TeX Live with latexmk and biber
      # for the report. Python itself and the Python dependencies come from uv.
      devShells = forEachSystem (pkgs: {
        default = pkgs.mkShell {
          packages = with pkgs; [
            git
            uv
            gmt
            texliveFull
          ];
        };
      });
    };
}
