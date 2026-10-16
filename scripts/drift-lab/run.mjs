// Bundle a Drift Lab reference tool with Drift Lab's own esbuild and run it:
//   node scripts/drift-lab/run.mjs validate|compare [evidence.json]|export [orbit-training.json] [--interop]
// DRIFT_LAB_ROOT defaults to the sibling ../drift-lab checkout; it must have node_modules installed.
import {createRequire} from 'node:module';
import {execFileSync} from 'node:child_process';
import {existsSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {resolve} from 'node:path';

const commands = ['validate', 'compare', 'export'];
const [command, ...args] = process.argv.slice(2);
if (!commands.includes(command)) {
  console.error(`usage: node scripts/drift-lab/run.mjs <${commands.join('|')}> [args]`);
  process.exit(2);
}
const here = fileURLToPath(new URL('./', import.meta.url));
const kernelRoot = resolve(here, '../..');
const labRoot = resolve(process.env.DRIFT_LAB_ROOT ?? resolve(kernelRoot, '../drift-lab'));
if (!existsSync(resolve(labRoot, 'src/physics/model.ts'))) throw new Error(`Not a Drift Lab checkout: ${labRoot} (set DRIFT_LAB_ROOT)`);
const {build} = createRequire(resolve(labRoot, 'package.json'))('esbuild');
const labSource = resolve(labRoot, 'src');
const output = resolve(kernelRoot, `.local/drift-lab/${command}.mjs`);
await build({
  entryPoints: [resolve(here, `${command}.ts`)], bundle: true, platform: 'node', format: 'esm', outfile: output, logLevel: 'warning',
  define: {'import.meta.env.BASE_URL': '"./"'},
  plugins: [{name: 'drift-lab', setup(b) {
    b.onResolve({filter: /^@drift-lab\//}, a => b.resolve(`./${a.path.slice('@drift-lab/'.length)}`, {kind: a.kind, resolveDir: labSource}));
  }}],
});
try {
  execFileSync(process.execPath, [output, ...args], {stdio: 'inherit', env: {...process.env, DRIFT_LAB_ROOT: labRoot, DRIFT_KERNEL_ROOT: kernelRoot}});
} catch (error) {
  process.exit(error.status ?? 1);
}
