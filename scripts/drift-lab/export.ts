import {writeFileSync,mkdirSync} from 'node:fs';
import {resolve,dirname} from 'node:path';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {configFor,orbitParameters,reference,labRoot,kernelRoot} from './reference';
import {doubleBoostScenario,flatScenarios,nativeScenarios,at50,equipmentScenario} from './scenarios';

const positional=process.argv.slice(2).filter(a=>!a.startsWith('--'));
const output=resolve(positional[0]??resolve(kernelRoot,'.local/orbit-training.json'));
const p=orbitParameters();
const config=configFor({name:'training configuration',parameters:p,inputs:[]});
const {inputs:_inputs,...physics}=config;
const content={...physics,metadata:{schema:1,kart:'orbit',parametersComposed:true,sourceRevision:execFileSync('git',['rev-parse','HEAD'],{cwd:labRoot,encoding:'utf8'}).trim(),purpose:'Local private training preset; do not commit to drift-kernel'}};
const hash=createHash('sha256').update(JSON.stringify(physics)).digest('hex');
mkdirSync(dirname(output),{recursive:true});writeFileSync(output,JSON.stringify({...content,metadata:{...content.metadata,physicsSha256:hash}},null,2)+'\n');
if(process.argv.includes('--interop')){
 const baseline=[...flatScenarios.slice(0,5),...nativeScenarios,doubleBoostScenario(false),doubleBoostScenario(true)];
 const scenarios=[...baseline,...at50(baseline),equipmentScenario()];
 const fixtures=scenarios.map(s=>({name:s.name,config:configFor(s),expected:reference(s)}));
 const fixturePath=resolve(dirname(output),'python-interop.json');writeFileSync(fixturePath,JSON.stringify({schema:2,fixtures})+'\n');console.log(fixturePath);
}
console.log(output);
