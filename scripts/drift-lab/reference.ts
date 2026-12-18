import {createRequire} from 'node:module';
import {execFileSync} from 'node:child_process';
import {resolve} from 'node:path';
import {readFileSync} from 'node:fs';
import {DEFAULT_PARAMETERS,createInitialState,step} from '@drift-lab/physics/model';
import {kartCurves,registerKartPhysics,createKartParameters,KARTS} from '@drift-lab/physics/kart-profile';
import {NATIVE_CONTACT_CFG} from '@drift-lab/physics/native-contact-source';
import {colliderFor} from '@drift-lab/physics/ground-contact';
import {WALL_CURVES,WALL_ROTATION} from '@drift-lab/physics/wall-source';
import {TrackWorld} from '@drift-lab/track/world';
import type {InputFrame,Parameters,VehicleState,Telemetry} from '@drift-lab/physics/types';

function root(name:string){const value=process.env[name];if(!value)throw new Error(`${name} is not set; run through scripts/drift-lab/run.mjs`);return resolve(value);}
export const labRoot=root('DRIFT_LAB_ROOT');
export const kernelRoot=root('DRIFT_KERNEL_ROOT');
export const idle:InputFrame={throttle:true,brake:false,steer:0,drift:false,boost:false,smallBoost:false};
export interface Scenario {name:string;parameters?:Parameters;state?:VehicleState;inputs:InputFrame[];dt?:number;triangles?:number[];assistRanges?:{offset:number;count:number}[];smartAssist?:boolean;layers?:{offset:number;count:number;layer:number;normalSign?:number;inferred?:boolean}[]}
export interface NativeRun {states:VehicleState[];telemetry:Telemetry[]}
export function loadNative(){
 execFileSync(process.execPath,[resolve(kernelRoot,'scripts/build-node.mjs')],{stdio:'pipe'});
 return createRequire(import.meta.url)(resolve(kernelRoot,'build/drift_kernel.node')) as {simulate:(config:unknown)=>NativeRun};
}
export function configFor(s:Scenario){
 const parameters=s.parameters??DEFAULT_PARAMETERS;
 let scalars:Record<string,number>={};
 const id=parameters.physicsKartId??parameters.kartId;
 if(id&&id!==701100){
  const kart=KARTS.find(k=>k.kartId===id);if(!kart)throw new Error(`Unknown physics kart: ${id}`);
  scalars=JSON.parse(readFileSync(resolve(labRoot,'public/karts',kart.id,'physics.json'),'utf8')).scalars;
 }
 return {parameters,profile:{curves:kartCurves(parameters),scalars},
  contact:{scalars:Object.fromEntries(Object.entries(NATIVE_CONTACT_CFG).filter(([,v])=>typeof v==='number'||typeof v==='boolean').map(([k,v])=>[k,Number(v)])),curves:{fallToJumpCurve:NATIVE_CONTACT_CFG.fallToJumpCurve,fallToJumpLevelVelCurve:NATIVE_CONTACT_CFG.fallToJumpLevelVelCurve}},
  wall:{curves:WALL_CURVES,scalars:WALL_ROTATION},collider:colliderFor(parameters),state:s.state??createInitialState(),inputs:s.inputs,dt:s.dt??1/60,
  ...(s.triangles?{triangles:s.triangles,layers:s.layers??[],assistRanges:s.assistRanges??[],smartAssist:s.smartAssist??false}:{} )};
}
export function orbitParameters(){
 registerKartPhysics('orbit',JSON.parse(readFileSync(resolve(labRoot,'public/karts/orbit/physics.json'),'utf8')));
 return createKartParameters('orbit');
}
export function reference(s:Scenario):NativeRun{
 const p=s.parameters??DEFAULT_PARAMETERS,dt=s.dt??1/60;
 const world=s.triangles?new TrackWorld(new Float64Array(s.triangles),{x:0,y:0,z:0,heading:0},undefined,s.assistRanges??[],s.layers):undefined;
 world?.setSmartAssist(s.smartAssist??false);
 let state=structuredClone(s.state??createInitialState());const states:VehicleState[]=[],telemetry:Telemetry[]=[];
 for(const input of s.inputs){
  // Return the constrained state as the browser does. Assigning it over
  // next would retain expired optional fields such as wallRotation.
  const result=step(state,input,p,dt,world?{prepare:(v,d)=>world.prepare(v,p,d),sample:v=>world.sample(v,p),contact:(old,next,ay,d)=>world.constrain(old,next,ay,d,undefined,p,input.drift,true)}:undefined);
  state=result.state;states.push(structuredClone(state));telemetry.push(result.telemetry);
 }
 return {states,telemetry};
}
export function inputs(n:number,input:Partial<InputFrame>={}):InputFrame[]{return Array.from({length:n},()=>({...idle,...input}));}
export function differences(a:unknown,b:unknown,path='',out:{path:string;a:unknown;b:unknown}[]=[],abs=1e-7,rel=1e-8){
 if(typeof a==='number'){
  const angular=/\b(heading|slipAngle|previousSlipAngle)$/.test(path);
  const delta=typeof b==='number'?(angular?Math.atan2(Math.sin(a-b),Math.cos(a-b)):a-b):Infinity;
  if(typeof b!=='number'||!Number.isFinite(b)||Math.abs(delta)>abs+rel*Math.abs(a))out.push({path,a,b});
 }else if(a===null||typeof a!=='object'){
  if(a!==b)out.push({path,a,b});
 }else for(const [k,v]of Object.entries(a)){
  if(v!==undefined)differences(v,(b as Record<string,unknown>)?.[k],path?`${path}.${k}`:k,out,abs,rel);
 }
 return out;
}
