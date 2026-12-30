// Tests of planRequest in datagen_run.js (the samedata copy; plan Task 7): the page address that opens the generator
// with a shared plan and starts it, ?plan=<name>&dataset=<name>&autostart=1. Since 13 Dec 2026 (M5 Task 29, design
// 5.12) the address also takes site=0, the plan's run without site content, whose dataset is <plan>_nosite, or site=1,
// the run with it, as before. Run from the project root: node --test "scripts/samedata/sim3d/web/*.test.mjs".
import test from 'node:test';
import assert from 'node:assert/strict';
import { planRequest, nameProblem } from './datagen_run.js';

test('planRequest: the plan, the dataset and autostart of the address', () => {
  assert.deepEqual(planRequest('?plan=night-a&dataset=night-a-browser&autostart=1'),
    { plan: 'night-a', dataset: 'night-a-browser', autostart: true, site: true });
  assert.deepEqual(planRequest('plan=night-a&dataset=night-a-browser&autostart=1'),            // without the '?'
    { plan: 'night-a', dataset: 'night-a-browser', autostart: true, site: true });
  assert.deepEqual(planRequest('?autostart=1&dataset=gece_01&plan=night-a&x=y'),
    { plan: 'night-a', dataset: 'gece_01', autostart: true, site: true });
  assert.deepEqual(planRequest('?plan=night%2Da&dataset=gece%5F01&autostart=1'),
    { plan: 'night-a', dataset: 'gece_01', autostart: true, site: true });
  // autostart left out: the dialog opens with the plan, and nothing starts
  assert.deepEqual(planRequest('?plan=night-a&dataset=gece01'),
    { plan: 'night-a', dataset: 'gece01', autostart: false, site: true });
  // dataset left out (the spec's form ?plan=<name>&autostart=1): the plan's own name
  assert.deepEqual(planRequest('?plan=night-a&autostart=1'),
    { plan: 'night-a', dataset: 'night-a', autostart: true, site: true });
  // a plan's name is plan.py's plain name (letters, digits, '_' and '-'), at most 40 characters
  assert.deepEqual(planRequest('?plan=Night_12-a&dataset=gece01&autostart=1'),
    { plan: 'Night_12-a', dataset: 'gece01', autostart: true, site: true });
  assert.deepEqual(planRequest('?plan=night_a&autostart=1'),
    { plan: 'night_a', dataset: 'night_a', autostart: true, site: true });
  assert.deepEqual(planRequest(`?plan=${'x'.repeat(40)}&dataset=gece01`),
    { plan: 'x'.repeat(40), dataset: 'gece01', autostart: false, site: true });
});

test('planRequest: an address that names no plan asks for nothing', () => {
  for (const s of ['', '?', '?dataset=gece01&autostart=1', '?autostart=1', '?planx=night-a', '?site=0', undefined,
    null]) {
    assert.equal(planRequest(s), null, String(s));
  }
});

const refused = (s) => {
  const r = planRequest(s);
  assert.ok(r && typeof r.error === 'string' && r.error.length > 0, s);
  assert.deepEqual(Object.keys(r), ['error'], s);
  return r.error;
};

test('planRequest: a bad name, an autostart other than 1 or a parameter given twice is refused with the reason', () => {
  for (const bad of ['', 'x'.repeat(41), '../x', 'night.a', 'gece%20a', 'gece%2Fa', 'g%C3%BCn']) {
    assert.match(refused(`?plan=${bad}&dataset=gece01&autostart=1`), /plan adı/, bad);
  }
  assert.match(refused('?plan=Night&autostart=1'), /veri seti adı/);        // a plan name that is no dataset name, and no dataset
  for (const bad of ['Gece', 'a%20b', 'nul', '-x', '_x', 'x'.repeat(49), '', 'g%C3%BC']) {
    assert.match(refused(`?plan=night-a&dataset=${bad}&autostart=1`), /veri seti adı/, bad);
  }
  assert.ok(refused('?plan=night-a&dataset=Gece&autostart=1').includes(nameProblem('Gece')));
  assert.match(refused('?plan=-night&autostart=1'), /veri seti adı/);       // a plan name that is no dataset name, and no dataset
  for (const bad of ['0', 'true', 'yes', '', '2', '1 ']) {
    assert.match(refused(`?plan=night-a&dataset=gece01&autostart=${encodeURIComponent(bad)}`), /autostart/, bad);
  }
  for (const s of ['?plan=night-a&plan=night-b', '?plan=night-a&dataset=a&dataset=b', '?plan=night-a&autostart=1&autostart=1']) {
    assert.match(refused(s), /iki kez/, s);
  }
});

test('planRequest: site=0 asks for the plan\'s run without site content, whose dataset is <plan>_nosite; site=1 or no '
  + 'site for the run with it', () => {
  assert.deepEqual(planRequest('?plan=proto1213&site=0&autostart=1'),
    { plan: 'proto1213', dataset: 'proto1213_nosite', autostart: true, site: false });
  assert.deepEqual(planRequest('?site=0&plan=night-a'),
    { plan: 'night-a', dataset: 'night-a_nosite', autostart: false, site: false });
  // the no-site dataset may be named, as long as it is the plan's own
  assert.deepEqual(planRequest('?plan=night-a&dataset=night-a_nosite&site=0&autostart=1'),
    { plan: 'night-a', dataset: 'night-a_nosite', autostart: true, site: false });
  // site=1 asks for the run with site content, as an address without site does
  assert.deepEqual(planRequest('?plan=night-a&site=1&autostart=1'),
    { plan: 'night-a', dataset: 'night-a', autostart: true, site: true });
  assert.deepEqual(planRequest('?plan=night-a&dataset=gece01&site=1'), planRequest('?plan=night-a&dataset=gece01'));
  // a plan name of 40 characters still gives a dataset name (47 characters of at most 48)
  const long = 'x'.repeat(40);
  assert.deepEqual(planRequest(`?plan=${long}&site=0`),
    { plan: long, dataset: `${long}_nosite`, autostart: false, site: false });
  assert.equal(nameProblem(`${long}_nosite`), '');
  // a plan whose name ends in _nosite: its run without site content has a dataset of its own
  assert.deepEqual(planRequest('?plan=night-a_nosite&site=0'),
    { plan: 'night-a_nosite', dataset: 'night-a_nosite_nosite', autostart: false, site: false });
});

test('planRequest: a site other than 0 or 1, site given twice, or a dataset that does not fit the variant is refused',
  () => {
  for (const bad of ['', '2', '00', '01', ' 0', '0 ', '-0', '1 ', 'true', 'false', 'no', 'yes', 'nosite', '0,1']) {
    assert.match(refused(`?plan=night-a&site=${encodeURIComponent(bad)}&autostart=1`), /site değeri/, bad);
  }
  for (const s of ['?plan=night-a&site=0&site=0', '?plan=night-a&site=0&site=1&autostart=1']) {
    assert.match(refused(s), /site iki kez/, s);
  }
  // the run without site content goes to <plan>_nosite only
  for (const ds of ['night-a', 'gece01', 'night-b_nosite', 'night-a_nosite2', 'nosite']) {
    assert.match(refused(`?plan=night-a&dataset=${ds}&site=0&autostart=1`), /night-a_nosite olmalı/, ds);
  }
  // a dataset named <anything>_nosite holds a run without site content only
  for (const s of ['?plan=night-a&dataset=night-a_nosite', '?plan=night-a&dataset=night-a_nosite&site=1',
    '?plan=night-a&dataset=gece_nosite&autostart=1', '?plan=night-a_nosite&autostart=1']) {
    assert.match(refused(s), /_nosite.*site=0/, s);
  }
  // a plan name that gives no dataset name is refused, as without site
  assert.match(refused('?plan=Night&site=0&autostart=1'), /veri seti adı/);
});
