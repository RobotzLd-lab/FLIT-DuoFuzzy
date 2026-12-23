(() => {
  const rail = document.querySelector('#fl-rail');
  const shelf = rail.parentElement;
  const previous = document.querySelector('#fl-rail-prev');
  const next = document.querySelector('#fl-rail-next');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const planners = [
    ['flit', 'FLIT*'], ['fit', 'FIT*'], ['eit', 'EIT*'], ['ait', 'AIT*'],
    ['bit', 'BIT*'], ['prm', 'PRM*'], ['infrrt', 'Informed RRT*'], ['rrtc', 'RRT-Connect']
  ];
  const recordingDurationMs = 8000;
  const robots = [['aloha', 'Dual-arm'], ['g1', 'Unitree G1']];
  const recordings = planners.flatMap(([key, planner]) =>
    robots.map(([slug, robot]) => ({
      id: slug + '-' + key, robot, planner,
      mediaBase: 'assets/editorial/' + slug + '-origin/' + key
    }))
  );
  const panels = recordings.map(({id, planner}) => {
    const panel = document.createElement('button');
    panel.type = 'button';
    panel.className = 'fl-cover-panel';
    panel.dataset.recording = id;
    const img = document.createElement('img');
    img.alt = '';
    img.width = 288;
    img.height = 512;
    img.draggable = false;
    img.fetchPriority = id === recordings[0].id ? 'high' : 'low';
    const label = document.createElement('span');
    label.className = 'fl-film-name';
    label.textContent = planner;
    panel.append(img, label);
    rail.append(panel);
    return panel;
  });
  let index = 0;
  let inView = false;
  let hovering = false;
  let zone = 0;
  let zoneTimer;
  let cycleTimer;
  let generation = 0;
  let activeURL;
  let nextClip;
  let animation;
  let warmTimer;
  const clipUrl = i => recordings[i].mediaBase + '.gif';

  function discardNext() {
    nextClip?.controller.abort();
    nextClip = null;
  }

  function warmNext() {
    const network = navigator.connection;
    if (!inView || document.hidden || reducedMotion.matches || network?.saveData ||
        ['slow-2g', '2g', '3g'].includes(network?.effectiveType) || location.protocol === 'file:') return;
    const target = (index + 1) % recordings.length;
    const controller = new AbortController();
    // Keep at most one compressed GIF. A fresh URL starts it at frame zero.
    const data = fetch(clipUrl(target), {signal:controller.signal, priority:'low'})
      .then(response => response.ok ? response.blob() : null)
      .catch(() => null);
    nextClip = {target, controller, data};
  }
  let touchX, touchY;
  let swiped = false;

  function poster(i, pose = 'start') {
    return recordings[i].mediaBase + '-' + pose + '.gif';
  }

  function layout() {
    const length = recordings.length;
    panels.forEach((panel, i) => {
      const offset = (i - index + length * 1.5) % length - length / 2;
      panel.dataset.offset = String(Math.max(-3, Math.min(3, offset)));
      panel.inert = Math.abs(offset) > 2;
      panel.setAttribute('aria-pressed', String(offset === 0));
      if (Math.abs(offset) < 3) {
        const still = poster(i, offset < 0 ? 'goal' : 'start');
        if (panel.firstChild.getAttribute('src') !== still) panel.firstChild.src = still;
      }
    });
    localize();
  }

  function localize() {
    const zh = document.documentElement.lang.startsWith('zh');
    const item = recordings[index];
    previous.setAttribute('aria-label', zh ? '上一段实机演示' : 'Previous recording');
    next.setAttribute('aria-label', zh ? '下一段实机演示' : 'Next recording');
    rail.setAttribute('aria-label', (zh ? '实机演示，' : 'Robot recordings, ') +
      (index + 1) + ' / ' + recordings.length + ', ' + item.robot + ', ' + item.planner);
    panels.forEach((panel, i) => {
      const {robot, planner} = recordings[i];
      panel.setAttribute('aria-label', zh ? planner + '，' + robot + ' 实机演示' : planner + ' on ' + robot);
    });
  }

  function stopClip(selected) {
    generation++;
    clearTimeout(warmTimer);
    clearTimeout(cycleTimer);
    if (selected == null || nextClip?.target !== selected) discardNext();
    if (animation) {
      animation.onload = animation.onerror = null;
      animation.removeAttribute('src');
      animation.remove();
      animation = null;
    }
    if (activeURL) URL.revokeObjectURL(activeURL);
    activeURL = null;
  }

  function atEnd() {
    if (!hovering && !rail.matches(':focus-visible') && !rail.querySelector(':focus-visible') && !reducedMotion.matches) move(1);
    else cycleTimer = setTimeout(atEnd, recordingDurationMs);
  }

  async function startClip() {
    if (!inView || document.hidden) return;
    const token = ++generation;
    const panel = panels[index];
    if (nextClip?.target === index) {
      const blob = await nextClip.data;
      if (generation !== token) return;
      nextClip = null;
      if (blob) activeURL = URL.createObjectURL(blob);
    }
    // Leave the poster underneath while the browser decodes arriving GIF frames.
    const img = animation = new Image(288, 512);
    img.alt = '';
    img.draggable = false;
    img.style.cssText = 'position:absolute;inset:0';
    img.fetchPriority = 'high';
    img.onload = () => {
      if (generation !== token) return;
      cycleTimer = setTimeout(atEnd, recordingDurationMs);
      warmTimer = setTimeout(warmNext, 650);
    };
    img.onerror = () => {
      if (generation !== token) return;
      img.remove();
      cycleTimer = setTimeout(atEnd, recordingDurationMs);
    };
    img.src = activeURL || clipUrl(index);
    panel.insertBefore(img, panel.lastChild);
  }

  function move(step) {
    show((index + step + panels.length) % panels.length);
  }

  function show(selected) {
    if (selected === index) return;
    const hadKeyboardFocus = rail.querySelector(':focus-visible');
    stopClip(selected);
    index = selected;
    layout();
    if (hadKeyboardFocus) panels[index].focus({preventScroll:true});
    startClip();
  }

  function updateVisibility(visible) {
    stopClip();
    inView = visible;
    startClip();
  }

  function clearZone() {
    clearTimeout(zoneTimer);
    zone = 0;
  }

  function chooseEdge(event) {
    if (event.pointerType !== 'mouse' || event.buttons || event.target.closest('.fl-page-arrow')) return;
    const bounds = rail.getBoundingClientRect();
    const position = (event.clientX - bounds.left) / bounds.width;
    const direction = position < .30 ? -1 : position > .70 ? 1 : 0;
    if (direction === zone) return;
    clearZone();
    zone = direction;
    if (direction) {
      const card = event.target.closest('.fl-cover-panel');
      zoneTimer = setTimeout(() => card ? show(panels.indexOf(card)) : move(direction), 450);
    }
  }

  previous.addEventListener('click', () => move(-1));
  next.addEventListener('click', () => move(1));
  document.querySelector('#fl-shuffle').addEventListener('click', () => {
    clearZone();
    move(1 + Math.floor(Math.random() * (recordings.length - 1)));
  });
  shelf.addEventListener('pointerenter', event => { hovering = event.pointerType === 'mouse'; });
  shelf.addEventListener('pointermove', chooseEdge);
  shelf.addEventListener('pointerleave', () => { hovering = false; clearZone(); });
  for (const button of [previous, next]) button.addEventListener('pointerenter', clearZone);
  rail.addEventListener('click', event => {
    const panel = event.target.closest('.fl-cover-panel');
    if (!panel || panel.inert || (swiped && event.detail !== 0)) return;
    clearTimeout(zoneTimer);
    show(panels.indexOf(panel));
  });
  rail.addEventListener('keydown', event => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    move(event.key === 'ArrowLeft' ? -1 : 1);
  });
  rail.addEventListener('pointerdown', event => {
    clearTimeout(zoneTimer);
    swiped = false;
    if (event.pointerType === 'mouse') return;
    touchX = event.clientX; touchY = event.clientY;
  });
  rail.addEventListener('pointerup', event => {
    if (touchX === undefined) return;
    const dx = event.clientX - touchX, dy = event.clientY - touchY;
    touchX = touchY = undefined;
    if (Math.abs(dx) > 28 && Math.abs(dx) > Math.abs(dy)) {
      swiped = true;
      move(dx < 0 ? 1 : -1);
    }
  });
  rail.addEventListener('pointercancel', () => { touchX = touchY = undefined; });
  window.addEventListener('flit-language', localize);
  document.addEventListener('visibilitychange', () => updateVisibility(inView));
  layout();
  new IntersectionObserver(entries => updateVisibility(entries[entries.length - 1].isIntersecting)).observe(rail);
})();
