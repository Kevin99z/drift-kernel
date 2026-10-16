// Compare two Node addon builds bit-for-bit on exported trace fixtures: node node-compare.cjs A.node B.node fixtures.json
const [a, b, path] = process.argv.slice(2);
const A = require(require('path').resolve(a)), B = require(require('path').resolve(b));
const fixtures = JSON.parse(require('fs').readFileSync(path, 'utf8')).fixtures;
const canon = (v) => JSON.stringify(v, (k, x) => typeof x === 'number' ? Buffer.from(new Float64Array([x]).buffer).toString('hex') : x);
let steps = 0, bad = 0;
for (const f of fixtures) {
  const ra = canon(A.simulate(f.config)), rb = canon(B.simulate(f.config));
  steps += f.config.inputs.length; if (ra !== rb) { bad++; console.log('DIFFERENT', f.name); }
}
console.log(`${fixtures.length - bad}/${fixtures.length} fixtures identical, ${steps} steps`);
process.exit(bad ? 1 : 0);
