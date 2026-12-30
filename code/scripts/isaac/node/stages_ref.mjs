// The stages.js oracle of the Python port (scripts/isaac/jsnum.py, states.py and the modules built on them).
//
// Usage: node scripts/isaac/node/stages_ref.mjs <request.json> <response.json>
//
// The request is {"cases": [{"fn": name, "args": [...]}, ...]}. fn names an export of stages.js (a function is
// called with args, a constant is returned as it is and takes no args); "Math.hypot" or "Math.atan2" (V8's own);
// "Math.sin", "Math.cos" or "Number" with one argument; "effective": app.js applyStates (434-445) for args
// [elements, n, requested, mixed, sceneSeed], on n storeys without names (n a non-negative integer and requested an
// array, else the case throws); or "map" with args [fn, a list of argument lists], one result per list. The response
// is {"node": process.version, "stages_sha256": the sha256 of stages.js, "results": [one per case]}, where a Map is
// written as a list of [key, value] pairs in insertion order, undefined as null, and the numbers JSON cannot hold as
// strings: -0 as "-0", NaN as "NaN" and the infinities as "Infinity" and "-Infinity" (tests/conftest.py run_node
// reads them back). stages.js is imported from where it lies (scripts/cmp728/sim3d/web, frozen) and only read. The
// response is opened with the 'wx' flag, so an existing file is never overwritten; nothing else is written, and a
// failing case writes nothing at all.
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';

const STAGES = new URL('../../cmp728/sim3d/web/stages.js', import.meta.url);
const ST = await import(STAGES.href);

// app.js:43 and :47: the storey states whose columns and walls each have a state, and a new mixed storey's settings
const MIXED = ['stripping', 'erection'];
const mixedDefault = (k) => ({ share: 0.5, frontDir: 0, frontSeed: k + 1, halfShare: 0.15 });

/** app.js applyStates (434-445) with the page's variables as arguments: given is the draw's mixed array. */
function effective(elements, n, requested, given, sceneSeed) {
  if (!Number.isInteger(n) || n < 0 || !Array.isArray(requested)) {
    const seen = JSON.stringify([n, requested]);
    throw new Error(`effective needs a non-negative integer n and a requested array, not ${seen}`);
  }
  const storeys = Array.from({ length: n }, (_, k) => ({ index: k }));
  const mixed = storeys.map((_, k) => (MIXED.includes(requested[k]) ? (given[k] || mixedDefault(k)) : null));
  const eff = { ...ST.resolveStoreys(storeys, requested, { mixed }), element: new Map(), sceneSeed };
  for (let k = 0; k < n; k++) {
    if (!MIXED.includes(eff.state[k])) continue;
    const own = ST.assignMixed(elements, k, eff.state[k], { ...mixed[k], sceneSeed });
    for (const [id, v] of own) eff.element.set(id, v);
  }
  return eff;
}

/** f of the one argument of args (Math.sin, Math.cos and Number take exactly one). */
function one(name, f, args) {
  if (args.length !== 1) throw new Error(`${name} takes one argument, not ${args.length}`);
  return f(args[0]);
}

function run(fn, args) {
  if (fn === 'Math.hypot') return Math.hypot(...args);
  if (fn === 'Math.atan2') return Math.atan2(...args);
  if (fn === 'Math.sin') return one(fn, Math.sin, args);
  if (fn === 'Math.cos') return one(fn, Math.cos, args);
  if (fn === 'Number') return one(fn, Number, args);
  if (fn === 'effective') return effective(...args);
  if (fn === 'map') {
    const [name, lists] = args;
    if (args.length !== 2 || !Array.isArray(lists) || !lists.every(Array.isArray)) {
      throw new Error('map takes [fn, a list of argument lists]');
    }
    return lists.map((list) => run(name, list));
  }
  if (typeof fn !== 'string' || !Object.hasOwn(ST, fn)) {
    throw new Error(`stages.js has no export ${JSON.stringify(fn)}`);
  }
  if (typeof ST[fn] === 'function') return ST[fn](...args);
  if (args.length) throw new Error(`${fn} is a constant of stages.js and takes no arguments`);
  return ST[fn];
}

const [requestPath, responsePath] = process.argv.slice(2);
if (!requestPath || !responsePath) throw new Error('usage: node stages_ref.mjs <request.json> <response.json>');
const request = JSON.parse(readFileSync(requestPath, 'utf8'));
const results = request.cases.map(({ fn, args = [] }) => run(fn, args));
const response = {
  node: process.version,
  stages_sha256: createHash('sha256').update(readFileSync(STAGES)).digest('hex'),
  results,
};
// a number that JSON cannot hold as it is: -0, NaN and the infinities, written as strings that run_node reads back
const special = (v) => (Object.is(v, -0) ? '-0' : Number.isNaN(v) ? 'NaN' : v === Infinity ? 'Infinity'
  : v === -Infinity ? '-Infinity' : v);
const text = JSON.stringify(response, (_, v) => (v === undefined ? null : v instanceof Map ? [...v]
  : typeof v === 'number' ? special(v) : v));
writeFileSync(responsePath, text, { flag: 'wx' });
