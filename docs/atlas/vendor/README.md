# Vendored libraries

The atlas loads these files from here, not from a CDN, so the page works when unpkg or esm.sh is down or
blocked, and the code that runs is the code in this repository.

| File | Size | sha256 (first 16) |
|---|---|---|
| `OrbitControls-0.169.0.js` | 0.03 MB | `80efaadea4f8a636…` |
| `three-0.169.0.module.js` | 1.30 MB | `0a3368c165eea773…` |
| `zarrita-0.7.7.js` | 1.43 MB | `5e60ac740f424120…` |

| Library | Version | Licence | How the file was made |
|---|---|---|---|
| three.js | 0.169.0 | MIT | `build/three.module.js` and `examples/jsm/controls/OrbitControls.js` from the npm package, unchanged |
| zarrita | 0.7.7 | MIT | bundled with its dependencies (numcodecs 0.3.2 codecs as inlined WebAssembly, @zarrita/storage 0.2.1) into one ES module: |

```bash
npm install zarrita@0.7.7 esbuild@0.24.2
echo 'export * from "zarrita";' > entry.js
npx esbuild entry.js --bundle --format=esm --platform=browser --target=es2022 --minify --legal-comments=eof --outfile=zarrita-0.7.7.js
```

To upgrade, rebuild with the new version, rename the file, and change the import map in `../index.html`.
