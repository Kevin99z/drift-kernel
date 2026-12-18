import {before,describe,it} from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync,spawnSync} from 'node:child_process';
import {mkdtempSync,readFileSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {resolve} from 'node:path';
import {createHash} from 'node:crypto';
import {flatScenarios,nativeScenarios,canalScenario,doubleBoostScenario,seededScenario,at50,equipmentScenario} from './scenarios';
import {kernelRoot,loadNative,configFor,reference,inputs,differences,orbitParameters} from './reference';
import {createInitialState} from '@drift-lab/physics/model';
import {triggerStartBoost} from '@drift-lab/physics/start-boost';

describe('DriftKernel differential validation against Drift Lab',()=>{
 let native:ReturnType<typeof loadNative>;
 before(()=>{native=loadNative();},{timeout:120000});
 const scenarios=[...flatScenarios,...at50([...flatScenarios,...nativeScenarios,canalScenario(),doubleBoostScenario(false),doubleBoostScenario(true),...[1,42,617,98765].map(seededScenario)]),equipmentScenario()];
 for(const scenario of scenarios)it(scenario.name,()=>{
  const expected=reference(scenario),actual=native.simulate(configFor(scenario));
  assert.equal(actual.states.length,expected.states.length);
  for(let i=0;i<expected.states.length;i++){
   const diffs=[...differences(expected.states[i],actual.states[i],'state'),...differences(expected.telemetry[i],actual.telemetry[i],'telemetry')];
   assert.deepEqual(diffs.slice(0,4),[],`first mismatch at step ${i}`);
  }
 });
 it('uses loaded Orbit curves and start boost without new tuning parameters',()=>{
  const parameters=orbitParameters(),state=createInitialState();triggerStartBoost(state,parameters);
  const scenario={name:'orbit',parameters,state,inputs:[...inputs(300),...inputs(20,{steer:1,drift:true}),...inputs(120,{steer:1}),...inputs(40,{steer:-1,drift:true}),...inputs(200)]};
  const expected=reference(scenario),actual=native.simulate(configFor(scenario));
  for(let i=0;i<expected.states.length;i++)assert.deepEqual(differences(expected.states[i],actual.states[i]).slice(0,4),[],`step ${i}`);
 });
 for(const scenario of [...nativeScenarios,canalScenario()])it(scenario.name,()=>{
  const expected=reference(scenario),actual=native.simulate(configFor(scenario));
  for(let i=0;i<expected.states.length;i++){
   const diffs=[...differences(expected.states[i],actual.states[i],'state'),...differences(expected.telemetry[i],actual.telemetry[i],'telemetry')];
   assert.deepEqual(diffs.slice(0,4),[],`first mismatch at step ${i}`);
  }
  if(scenario.name.includes('crest')){assert.ok(expected.states.some(v=>!v.grounded));assert.ok(expected.states.some(v=>v.landings>0));}
 });
 it('restores the kart and pet timers during an active release',()=>{
  const scenario=equipmentScenario(),first=native.simulate(configFor(scenario));
  assert.ok(first.states[75].kartExceedRemaining!>0);
  assert.ok(first.states[116].petExceedRemaining!>0);
  for(const i of [75,116]){
   const rest=native.simulate(configFor({...scenario,state:first.states[i],inputs:scenario.inputs.slice(i+1)}));
   assert.deepEqual(rest.states,first.states.slice(i+1));
   assert.deepEqual(rest.telemetry,first.telemetry.slice(i+1));
  }
 });
 it('restores contact history and is isolated between runs',()=>{
  const scenario=nativeScenarios[1],first=native.simulate(configFor(scenario));
  const middle=90,rest=native.simulate(configFor({...scenario,state:first.states[middle-1],inputs:scenario.inputs.slice(middle)}));
  for(let i=0;i<rest.states.length;i++)assert.deepEqual(differences(first.states[i+middle],rest.states[i]),[]);
  const repeat=native.simulate(configFor(scenario));assert.deepEqual(repeat,first);
 });
 for(const scenario of [doubleBoostScenario(false),doubleBoostScenario(true),...[1,42,617,98765].map(seededScenario)])it(scenario.name,()=>{
  const expected=reference(scenario),actual=native.simulate(configFor(scenario));
  for(let i=0;i<expected.states.length;i++)assert.deepEqual(differences(expected.states[i],actual.states[i],'state').slice(0,4),[],`step ${i}`);
  if(scenario.name.includes('boost'))assert.equal(actual.states.at(-1)!.smallBoostUsed,2);
 });
 it('returns a catchable error when native stepping exceeds its budget',()=>{
  const config=configFor({...nativeScenarios[0],triangles:[],layers:[],state:{...createInitialState(),velocity:{x:1e7,z:0}},inputs:inputs(1)});
  const code=`const k=require(process.argv[1]);const c=JSON.parse(require('node:fs').readFileSync(0,'utf8'));try{k.simulate(c);process.exitCode=2}catch(e){console.log(e.message)}`;
  const child=spawnSync(process.execPath,['-e',code,resolve(kernelRoot,'build/drift_kernel.node')],{input:JSON.stringify(config),encoding:'utf8',timeout:5000});
  assert.equal(child.signal,null);assert.equal(child.status,0);assert.match(child.stdout,/budget/);
 });
 it('rejects nonfinite force results without corrupting a trace',()=>{
  const c=configFor(scenarios[0]);assert.throws(()=>native.simulate({...c,parameters:{...c.parameters,mass:Number.MIN_VALUE}}),/Nonfinite/);
 });
 for(const enabled of [false,true])it(`preserves smart-assist range eligibility (${enabled})`,()=>{
  const scenario={...nativeScenarios[0],inputs:inputs(30),assistRanges:[{offset:0,count:18}],smartAssist:enabled};
  const expected=reference(scenario),actual=native.simulate(configFor(scenario));
  for(let i=0;i<expected.states.length;i++)assert.deepEqual(differences(expected.states[i],actual.states[i],'state'),[]);
 });
 it('preserves explicit reversed normalSign provenance',()=>{
  const t=nativeScenarios[0].triangles!,reversed:number[]=[];for(let i=0;i<t.length;i+=9)reversed.push(...t.slice(i,i+3),...t.slice(i+6,i+9),...t.slice(i+3,i+6));
  const scenario={...nativeScenarios[0],triangles:reversed,layers:[{offset:0,count:18,layer:13,normalSign:-1}],inputs:inputs(30)};
  const expected=reference(scenario),actual=native.simulate(configFor(scenario));
  for(let i=0;i<expected.states.length;i++)assert.deepEqual(differences(expected.states[i],actual.states[i],'state'),[]);
 });
 it('rejects unsupported takeover state instead of falling back',()=>{
  assert.throws(()=>native.simulate({...configFor(scenarios[0]),state:{...createInitialState(),gravityWarp:{}}}),/Unsupported/);
 });
 it('rejects invalid discrete state and enormous geometry before simulation',()=>{
  assert.throws(()=>native.simulate({...configFor(scenarios[0]),state:{...createInitialState(),smallBoostChain:8}}));
  assert.throws(()=>native.simulate({...configFor(scenarios[0]),triangles:[-1e100,0,0,1e100,0,0,0,0,1e100]}));
 });
 it('bounds ray traversal even when all geometry is empty',()=>{
  const c=configFor({...nativeScenarios[0],triangles:[],layers:[],inputs:inputs(1),state:{...createInitialState(),pitch:.7,heading:.7}});
  assert.throws(()=>native.simulate({...c,contact:{...c.contact,scalars:{...c.contact.scalars,contactExDis:1e7}}}),/budget|bounds/);
 });
 it('rejects invalid dt and inputs',()=>{
  assert.throws(()=>native.simulate({...configFor(scenarios[0]),dt:0}));
  assert.throws(()=>native.simulate({...configFor(scenarios[0]),inputs:[{...inputs(1)[0],steer:.5}]}));
 });
});

describe('private training configuration export',()=>{
 it('writes composed Orbit source data to the requested path',()=>{
  const directory=mkdtempSync(resolve(tmpdir(),'drift-training-'));
  try{
   const output=resolve(directory,'vehicle.json');
   execFileSync(process.execPath,[resolve(kernelRoot,'scripts/drift-lab/run.mjs'),'export',output],{stdio:'pipe'});
   const config=JSON.parse(readFileSync(output,'utf8'));
   assert.equal(config.parameters.kartId,700723);
   assert.equal(config.metadata.parametersComposed,true);
   assert.ok(Object.keys(config.profile.curves).length>40);
   assert.equal(config.collider.contactOffsets.length,4);
   assert.equal(config.state.nitroStock,0);
   const {metadata,...physics}=config;
   assert.equal(createHash('sha256').update(JSON.stringify(physics)).digest('hex'),metadata.physicsSha256);
  }finally{rmSync(directory,{recursive:true,force:true});}
 });
});
