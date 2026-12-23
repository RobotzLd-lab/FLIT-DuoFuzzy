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
    // The initial three cards are present even before deferred scripts run.
    const existing = rail.querySelector('[data-recording="' + id + '"]');
    if (existing) {
      rail.append(existing);
      return existing;
    }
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
  const compact = matchMedia('(max-width:480px)');
  const streamBase = i => 'assets/editorial/stream/' + recordings[i].id;
  const useVideo = !!document.createElement('video').canPlayType('video/mp4; codecs="avc1.42E01E"');
  const clipUrl = i => useVideo ? streamBase(i) + '.mp4' : recordings[i].mediaBase + '.gif';

  function discardNext() {
    nextClip?.controller.abort();
    nextClip = null;
  }

  function warmNext() {
    const network = navigator.connection;
    if (!useVideo || !inView || document.hidden || reducedMotion.matches || network?.saveData ||
        ['slow-2g', '2g', '3g'].includes(network?.effectiveType) || location.protocol === 'file:') return;
    const target = (index + 1) % recordings.length;
    const controller = new AbortController();
    // Keep at most one buffered clip. A fresh URL starts it at frame zero.
    const data = fetch(clipUrl(target), {signal:controller.signal, priority:'low'})
      .then(response => response.ok ? response.blob() : null)
      .catch(() => null);
    nextClip = {target, controller, data};
  }
  let touchX, touchY;
  let swiped = false;

  function poster(i, pose = 'start') {
    return streamBase(i) + '-' + pose + '.webp';
  }

  function layout() {
    const length = recordings.length;
    panels.forEach((panel, i) => {
      const offset = (i - index + length * 1.5) % length - length / 2;
      panel.dataset.offset = String(Math.max(-3, Math.min(3, offset)));
      panel.inert = Math.abs(offset) > 2;
      panel.setAttribute('aria-pressed', String(offset === 0));
      if (Math.abs(offset) <= (compact.matches ? 1 : 2)) {
        const still = poster(i, offset < 0 ? 'goal' : 'start');
        const image = panel.firstChild;
        if (image.getAttribute('src') !== still) {
          image.onerror = () => {
            image.onerror = null;
            image.src = recordings[i].mediaBase + (offset < 0 ? '-goal.gif' : '-start.gif');
          };
          image.src = still;
        }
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
      animation.onload = animation.onerror = animation.onplaying = animation.onended = null;
      if (animation instanceof HTMLVideoElement) animation.pause();
      animation.removeAttribute('src');
      if (animation instanceof HTMLVideoElement) animation.load();
      animation.remove();
      animation = null;
    }
    if (activeURL) URL.revokeObjectURL(activeURL);
    activeURL = null;
  }

  function atEnd() {
    if (navigator.connection?.saveData || reducedMotion.matches) return;
    if (!hovering && !rail.matches(':focus-visible') && !rail.querySelector(':focus-visible')) {
      move(1);
    } else if (animation instanceof HTMLVideoElement) {
      animation.play().catch(() => {});
    } else {
      cycleTimer = setTimeout(atEnd, recordingDurationMs);
    }
  }

  async function startClip(manual = false) {
    if (!inView || document.hidden) return;
    if (!manual && (reducedMotion.matches || navigator.connection?.saveData)) return;
    const token = ++generation;
    const panel = panels[index];
    // Let the selected still paint before starting a large transfer.
    if (!manual) {
      await panel.firstChild.decode().catch(() => {});
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      if (generation !== token) return;
    }
    if (nextClip?.target === index) {
      const blob = await nextClip.data;
      if (generation !== token) return;
      nextClip = null;
      if (blob) activeURL = URL.createObjectURL(blob);
    }
    function playGif() {
      if (generation !== token) return;
      const img = animation = new Image(288, 512);
      img.alt = '';
      img.draggable = false;
      img.style.cssText = 'position:absolute;inset:0';
      img.onload = () => {
        if (generation !== token) return;
        cycleTimer = setTimeout(atEnd, recordingDurationMs);
      };
      img.onerror = () => {
        if (generation !== token) return;
        img.remove();
        cycleTimer = setTimeout(atEnd, recordingDurationMs);
      };
      img.src = recordings[index].mediaBase + '.gif';
      panel.insertBefore(img, panel.lastChild);
    }
    if (!useVideo) return playGif();
    const video = animation = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.setAttribute('aria-hidden', 'true');
    video.style.visibility = 'hidden';
    video.onplaying = () => {
      video.style.visibility = '';
      // Warm at most one successor, after current playback is established.
      video.onplaying = null;
      warmTimer = setTimeout(warmNext, 4500);
    };
    video.onended = atEnd;
    video.onerror = () => {
      if (generation !== token || animation !== video) return;
      video.remove();
      clearTimeout(warmTimer);
      discardNext();
      playGif();
    };
    video.src = activeURL || clipUrl(index);
    panel.insertBefore(video, panel.lastChild);
    // A browser that blocks autoplay can still play on a click of the active card.
    video.play().catch(() => {});
  }

  function move(step) {
    show((index + step + panels.length) % panels.length);
  }

  function show(selected) {
    if (selected === index) {
      if (!animation) { stopClip(); startClip(true); }
      else if (animation instanceof HTMLVideoElement && animation.paused) animation.play().catch(() => {});
      return;
    }
    const hadKeyboardFocus = rail.querySelector(':focus-visible');
    stopClip(selected);
    index = selected;
    layout();
    if (hadKeyboardFocus) panels[index].focus({preventScroll:true});
    startClip(true);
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
  compact.addEventListener('change', layout);
  reducedMotion.addEventListener('change', () => updateVisibility(inView));
  window.addEventListener('flit-language', localize);
  document.addEventListener('visibilitychange', () => updateVisibility(inView));
  layout();
  new IntersectionObserver(entries => updateVisibility(entries[entries.length - 1].isIntersecting)).observe(rail);
})();
