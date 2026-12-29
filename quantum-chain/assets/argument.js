(() => {
  const map = document.querySelector('.argument');
  if (!map) return;
  const lab = map.querySelector('.arg-lab');
  const answer = lab.querySelector('.arg-answer');
  const buttons = [...lab.querySelectorAll('button[data-option]')];
  const turns = ['00', '10', '11', '01'];
  const signed = n => n > 0 ? '+' + n : String(n).replace('-', '−');
  function compare(j) {
    const target = turns[j];
    lab.querySelectorAll('[data-target] .arg-bit').forEach((bit,k) => {
      bit.textContent = bit.dataset.on = target[k];
    });
    const counts = ['10','01'].map(bits => {
      // The other ring is 00 on both sides of each test.
      return 2 + Number(bits[0] === target[0]) + Number(bits[1] === target[1]);
    });
    lab.querySelectorAll('[data-cost]').forEach((el,k) => el.textContent = counts[k]);
    lab.querySelectorAll('[data-score]').forEach((el,k) => el.textContent = signed(counts[k]-2));
    if (counts[0] === counts[1]) {
      answer.textContent = 'Both score +1. Try 10 on ring 1 and see which preparation the test favors.';
    } else {
      const first = counts[0] > counts[1];
      answer.textContent = (first ? 'A' : 'B') + ' matches all four outputs and scores +2. ' + (first ? 'B' : 'A') + ' scores 0. One new test breaks the tie.';
    }
  }
  function turn(j) {
    lab.querySelector('[data-arm]').style.transform = 'rotate(' + (-90*j) + 'deg)';
    answer.textContent = [
      '00 represents 1. Choose a quarter turn to follow the pair around the circle.',
      '10 represents i. The second bit takes the old first bit. The first takes the opposite of the old second.',
      '11 represents −1. Both bits have reversed. Two quarter turns act like multiplication by −1.',
      '01 represents −i. This pair and 10 each match 00 in one place, yet face opposite directions.',
      '00 represents 1 again. The pair returns to its starting point after four quarter turns.'
    ][j];
  }
  function order(j) {
    lab.querySelector('.arg-equation').innerHTML = j === 0 ?
      '(<i>I</i> ⊗ <i>B</i>)(<i>A</i> ⊗ <i>I</i>) = <i>A</i> ⊗ <i>B</i>' :
      '(<i>A</i> ⊗ <i>I</i>)(<i>I</i> ⊗ <i>B</i>) = <i>A</i> ⊗ <i>B</i>';
    answer.textContent = j ?
      'Read B first. Reading A leaves B’s answer intact. Both runs finish with the same records.' :
      'Read A first. Reading B leaves A’s answer intact. The two orders give the same total cost.';
  }
  function share(j) {
    lab.querySelectorAll('.arg-bars span').forEach((el,k) => {
      el.textContent = el.dataset.part = k <= j ? 'A' : 'B';
    });
    lab.querySelector('[data-share]').textContent = (j+1)+' / 4';
    answer.textContent = 'A accounts for ' + ['one quarter','half','three quarters'][j] + ' of the cost. We have no count of how often A occurs.';
  }
  function compareScope(j) {
    const rows = [
      ['Supplied rule','Supplied record law','Conditional result'],
      ['Drawn movers','Drawn record places','One construction'],
      ['Needs physical evidence','Needs physical evidence','Open question']
    ];
    lab.querySelectorAll('dd').forEach((el,k) => el.textContent = rows[j][k]);
    answer.textContent = [
      'V1.8 took two premises alongside the calculus. One governed the moves. The other specified a joint task and its record costs.',
      'V1.9 proves the motion and record rules for one drawing. We chose its wiring and unit cost.',
      'We would need to show why a physical system realizes the required moves, the joint task and the record law.'
    ][j];
  }
  const render = {'k1k2':compare, k3:turn, k4:order, 'far-end':share, calls:compareScope}[map.dataset.board];
  for (const [j, btn] of buttons.entries()) {
    btn.addEventListener('click', () => {
      lab.dataset.state = j;
      buttons.forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
      render(j);
    });
  }
  // Older bookmarks can refer to a card, an alias inside it, or the map itself.
  function reveal() {
    const el = document.getElementById(location.hash.slice(1));
    const archive = el?.closest('.arg-archive');
    if (archive && !archive.open) {
      archive.open = true;
      requestAnimationFrame(() => el.scrollIntoView({block:'nearest'}));
    }
  }
  reveal();
  window.addEventListener('hashchange', reveal);
  document.addEventListener('click', e => {
    if (e.target.closest('a[href="#argument-history"]')) document.getElementById('argument-history').open = true;
  });
})();
