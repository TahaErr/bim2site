// The V8 oracle of jsmath.py: Math.log and Math.hypot with any number of arguments (M4 Task 1).
//
// Usage: node scripts/isaac/node/jsmath_ref.mjs <request.json> <response.json>
//
// The request is {"cases": [{"fn": "log" | "hypot", "args": [[...], ...]}, ...]}: a case holds a list of argument
// lists, and its result is the list of fn's values, one per argument list ("log" takes exactly one argument). The
// numbers that JSON cannot hold travel as strings both ways: -0 as "-0", NaN as "NaN" and the infinities as "Infinity"
// and "-Infinity" (tests/conftest.py run_node reads them back); any other string or value that is not a number is
// refused. The response is {"node": process.version, "results": [one list per case]}. It is opened with the 'wx' flag,
// so an existing file is never overwritten; nothing else is written, and a failing case writes nothing at all.
import { readFileSync, writeFileSync } from 'node:fs';

const DECODED = { '-0': -0, NaN: NaN, Infinity: Infinity, '-Infinity': -Infinity };

/** A request value as the number it stands for; an Error for anything else. */
function decode(v) {
  if (typeof v === 'string' && Object.hasOwn(DECODED, v)) return DECODED[v];
  if (typeof v !== 'number') throw new Error(`not a number: ${JSON.stringify(v)}`);
  return v;
}

function run(fn, args) {
  if (!Array.isArray(args) || !args.every(Array.isArray)) throw new Error('args must be a list of argument lists');
  const lists = args.map((list) => list.map(decode));
  if (fn === 'log') {
    return lists.map((list) => {
      if (list.length !== 1) throw new Error(`log takes one argument, not ${list.length}`);
      return Math.log(list[0]);
    });
  }
  if (fn === 'hypot') return lists.map((list) => Math.hypot(...list));
  throw new Error(`jsmath_ref has no fn ${JSON.stringify(fn)}`);
}

const [requestPath, responsePath] = process.argv.slice(2);
if (!requestPath || !responsePath) throw new Error('usage: node jsmath_ref.mjs <request.json> <response.json>');
const request = JSON.parse(readFileSync(requestPath, 'utf8'));
const results = request.cases.map(({ fn, args = [] }) => run(fn, args));
const response = { node: process.version, results };
// a number that JSON cannot hold as it is: -0, NaN and the infinities, written as strings that run_node reads back
const special = (v) => (Object.is(v, -0) ? '-0' : Number.isNaN(v) ? 'NaN' : v === Infinity ? 'Infinity'
  : v === -Infinity ? '-Infinity' : v);
const text = JSON.stringify(response, (_, v) => (typeof v === 'number' ? special(v) : v));
writeFileSync(responsePath, text, { flag: 'wx' });
