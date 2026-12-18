import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve,dirname} from 'node:path';
import {performance} from 'node:perf_hooks';
import {loadNative,configFor,reference,differences,labRoot,kernelRoot,orbitParameters,type Scenario} from './reference';
import {flatScenarios,nativeScenarios,canalScenario,doubleBoostScenario,seededScenario,at50,equipmentScenario} from './scenarios';
import {createInitialState} from '@drift-lab/physics/model';
import {triggerStartBoost} from '@drift-lab/physics/start-boost';
const native=loadNative(),parameters=orbitParameters(),state=createInitialState();triggerStartBoost(state,parameters);
const baseline:Scenario[]=[...flatScenarios,...nativeScenarios,canalScenario(),doubleBoostScenario(false),doubleBoostScenario(true),...[1,42,617,98765].map(seededScenario),{...flatScenarios[2],name:'Orbit start boost and drift',parameters,state}];
const scenarios=[...baseline,...at50(baseline),equipmentScenario()];
const results=scenarios.map(s=>{
 const start=performance.now(),expected=reference(s),tsMs=performance.now()-start;
 const nstart=performance.now(),actual=native.simulate(configFor(s)),nativeTraceMs=performance.now()-nstart;
 let mismatch:null|{step:number;fields:unknown[]}=null,maxPositionError=0,maxVelocityError=0;
 for(let i=0;i<expected.states.length;i++){
  const a=expected.states[i],b=actual.states[i];
  maxPositionError=Math.max(maxPositionError,Math.hypot(a.position.x-b.position.x,a.position.z-b.position.z,a.height-b.height));
  maxVelocityError=Math.max(maxVelocityError,Math.hypot(a.velocity.x-b.velocity.x,a.velocity.z-b.velocity.z,a.verticalVelocity-b.verticalVelocity));
  const delta=[...differences(a,b,'state'),...differences(expected.telemetry[i],actual.telemetry[i],'telemetry')];if(!mismatch&&delta.length)mismatch={step:i,fields:delta.slice(0,5)};
 }
 return {name:s.name,steps:s.inputs.length,dt:s.dt??1/60,passed:mismatch===null,maxPositionErrorMetres:maxPositionError,maxVelocityErrorMetresPerSecond:maxVelocityError,firstMismatch:mismatch,tsTraceMs:tsMs,nativeTraceMs,
  events:{landings:actual.states.at(-1)?.landings,smallBoostUsed:actual.states.at(-1)?.smallBoostUsed,nitroUsed:actual.states.at(-1)?.nitroUsed}};
});
const sourceHash=createHash('sha256');for(const f of ['include/driftkernel/kernel.hpp','src/kernel.cpp','src/dynamics.cpp','src/boost.cpp','src/contact.cpp','bindings/node/addon.cpp','bindings/race_io.hpp','src/race.cpp','include/driftkernel/race.hpp','include/driftkernel/core/contact.hpp','include/driftkernel/core/dynamics.hpp','include/driftkernel/core/boost.hpp'])sourceHash.update(readFileSync(resolve(kernelRoot,f)));
const revision=(cwd:string)=>execFileSync('git',['rev-parse','HEAD'],{cwd,encoding:'utf8'}).trim();
const report={schema:1,nativeRevision:revision(kernelRoot),referenceRevision:revision(labRoot),nativeSourceSha256:sourceHash.digest('hex'),description:'TS reference versus C++ static 3D kernel. Native timing includes configuration parsing, world construction and full Node trace serialization; not a training throughput benchmark. Numeric tolerance: 1e-7 absolute + 1e-8 relative; yaw/slip angles compared modulo 2π. No original game process was measured.',createdAt:new Date().toISOString(),node:process.version,platform:process.platform,arch:process.arch,results};
const output=resolve(process.argv[2]??resolve(kernelRoot,'docs/evidence/drift-lab-parity.json'));mkdirSync(dirname(output),{recursive:true});writeFileSync(output,JSON.stringify(report,null,2)+'\n');
for(const r of results)console.log(`${r.passed?'PASS':'FAIL'} ${r.name}: ${r.steps} steps; max position error ${r.maxPositionErrorMetres.toExponential(3)} m`);
console.log(output);if(results.some(r=>!r.passed))process.exitCode=1;
