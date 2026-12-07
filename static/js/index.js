/* SyncWorld project page: vanilla JS, no dependencies.
   nav + scroll-spy, scroll-reveal, hero video, figure lightbox, results chart hover,
   off-screen pausing of looping clips, DoF selector, BibTeX copy, policy examples gallery. */
(function () {
  'use strict';

  var motionQuery = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
  var hasIO = 'IntersectionObserver' in window;

  function reducedMotion() {
    return !!(motionQuery && motionQuery.matches);
  }

  function toArray(list) {
    return Array.prototype.slice.call(list);
  }

  function playSafe(video) {
    var promise = video.play();
    if (promise && promise.catch) {
      promise.catch(function () { /* autoplay policies may require a user gesture */ });
    }
  }

  /* ---------- slim section nav + scroll-spy ---------- */
  function initSectionNav() {
    var nav = document.querySelector('[data-section-nav]');
    if (!nav) { return; }
    var hero = document.querySelector('.hero');
    var linksBox = nav.querySelector('.section-nav__links');
    var links = toArray(nav.querySelectorAll('[data-nav-link]'));
    var targets = links.map(function (link) {
      return document.getElementById(link.getAttribute('href').slice(1));
    });
    var current = null;
    var ticking = false;

    function update() {
      ticking = false;
      var y = window.pageYOffset || document.documentElement.scrollTop;
      nav.classList.toggle('is-visible', y > (hero ? hero.offsetHeight * 0.55 : 240));

      var probe = window.innerHeight * 0.32;
      var active = null;
      targets.forEach(function (target, i) {
        if (target && target.getBoundingClientRect().top <= probe) { active = links[i]; }
      });
      if (active === current) { return; }
      current = active;
      links.forEach(function (link) {
        var on = link === active;
        link.classList.toggle('is-active', on);
        if (on) { link.setAttribute('aria-current', 'location'); } else { link.removeAttribute('aria-current'); }
      });
      // keep the active link visible when the link row scrolls (narrow screens)
      if (active && linksBox && linksBox.scrollWidth > linksBox.clientWidth + 2) {
        var r = active.getBoundingClientRect();
        var b = linksBox.getBoundingClientRect();
        if (r.left < b.left + 8 || r.right > b.right - 8) {
          linksBox.scrollLeft += r.left - b.left - 24;
        }
      }
    }

    function request() {
      if (!ticking) { ticking = true; window.requestAnimationFrame(update); }
    }

    window.addEventListener('scroll', request, { passive: true });
    window.addEventListener('resize', request);
    update();
  }

  /* ---------- scroll-reveal (armed only when motion is welcome) ---------- */
  function initReveal() {
    if (!hasIO || reducedMotion()) { return; }
    var selector = [
      '.abstract-section .column > *',
      '.result-section > .title',
      '.result-section > .content',
      '.result-section > .section-kicker',
      '.result-section > .columns',
      '.paper-figure',
      '.results-lead',
      '.results-chart',
      '.dof-case',
      '.cross-view-video-stack > .columns',
      '.pex-intro',
      '.pex-toolbar',
      '.pex-card',
      '.citation-section .column > *',
      '.related-work-heading',
      '.related-work-grid > .column'
    ].join(',');
    var items = toArray(document.querySelectorAll(selector));
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-revealed');
          observer.unobserve(entry.target);
        }
      });
    }, { rootMargin: '0px 0px -6% 0px', threshold: 0.06 });
    items.forEach(function (el) {
      el.classList.add('reveal-item');
      observer.observe(el);
    });
    document.documentElement.classList.add('reveal-ready');
  }

  /* ---------- hero video: poster + large play button, silent video, never autoplays ---------- */
  function initHeroVideo() {
    var shell = document.querySelector('[data-promo-video]');
    if (!shell) { return; }
    var video = shell.querySelector('video');
    var button = shell.querySelector('[data-hero-play]');
    var title = shell.querySelector('[data-hero-play-title]');
    if (!video || !button) { return; }

    video.removeAttribute('controls');
    button.hidden = false;

    button.addEventListener('click', function () {
      video.controls = true;
      shell.classList.add('is-playing');
      playSafe(video);
    });
    video.addEventListener('play', function () {
      video.controls = true;
      shell.classList.add('is-playing');
    });
    video.addEventListener('ended', function () {
      shell.classList.remove('is-playing');
      video.controls = false;
      if (title) { title.textContent = 'Watch Again'; }
      button.setAttribute('aria-label', 'Replay the SyncWorld video (40 seconds)');
    });
  }

  /* ---------- figure lightbox ---------- */
  function initLightbox() {
    var triggers = toArray(document.querySelectorAll('[data-lightbox]'));
    if (!triggers.length) { return; }
    var box = null;
    var img = null;
    var caption = null;
    var closeButton = null;
    var lastFocus = null;
    var hideTimer = 0;

    function build() {
      box = document.createElement('div');
      box.className = 'lightbox';
      box.hidden = true;
      box.setAttribute('role', 'dialog');
      box.setAttribute('aria-modal', 'true');
      box.setAttribute('aria-label', 'Enlarged figure');

      closeButton = document.createElement('button');
      closeButton.type = 'button';
      closeButton.className = 'lightbox__close';
      closeButton.setAttribute('aria-label', 'Close');
      closeButton.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M6 6l12 12M18 6L6 18"/></svg>';

      var figure = document.createElement('figure');
      figure.className = 'lightbox__figure';
      var scroller = document.createElement('div');
      scroller.className = 'lightbox__scroller';
      img = document.createElement('img');
      img.alt = '';
      caption = document.createElement('figcaption');
      caption.className = 'lightbox__caption';
      scroller.appendChild(img);
      figure.appendChild(scroller);
      figure.appendChild(caption);
      box.appendChild(closeButton);
      box.appendChild(figure);
      document.body.appendChild(box);

      box.addEventListener('click', function (event) {
        if (event.target === box || event.target === figure || event.target === caption) { close(); }
      });
      closeButton.addEventListener('click', close);
      document.addEventListener('keydown', function (event) {
        if (box.hidden) { return; }
        if (event.key === 'Escape') { event.preventDefault(); close(); }
        if (event.key === 'Tab') { event.preventDefault(); closeButton.focus(); }
      });
    }

    function open(trigger) {
      if (!box) { build(); }
      window.clearTimeout(hideTimer);
      var source = trigger.querySelector('img');
      var figure = trigger.closest('figure');
      var figcaption = figure ? figure.querySelector('figcaption') : null;
      img.src = trigger.getAttribute('href');
      img.alt = source ? source.alt : '';
      caption.textContent = figcaption ? figcaption.textContent : '';
      lastFocus = document.activeElement;
      box.hidden = false;
      document.documentElement.classList.add('has-lightbox');
      window.requestAnimationFrame(function () { box.classList.add('is-open'); });
      closeButton.focus();
    }

    function close() {
      box.classList.remove('is-open');
      document.documentElement.classList.remove('has-lightbox');
      hideTimer = window.setTimeout(function () { box.hidden = true; }, reducedMotion() ? 0 : 200);
      if (lastFocus && lastFocus.focus) { lastFocus.focus(); }
    }

    triggers.forEach(function (trigger) {
      trigger.addEventListener('click', function (event) {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) { return; }
        event.preventDefault();
        open(trigger);
      });
    });
  }

  /* ---------- results chart: per-bar hover readout (values are also printed at the bar tips) ---------- */
  function initResultsChart() {
    var chart = document.querySelector('[data-results-chart]');
    if (!chart) { return; }
    var plot = chart.querySelector('.results-plot');
    var tip = chart.querySelector('[data-results-tip]');
    if (!plot || !tip) { return; }
    var tipValue = tip.querySelector('strong');
    var tipLabel = tip.querySelector('span');

    toArray(chart.querySelectorAll('.results-row')).forEach(function (row) {
      row.addEventListener('pointerenter', function () {
        var bar = row.querySelector('.results-bar');
        var plotBox = plot.getBoundingClientRect();
        var barBox = bar.getBoundingClientRect();
        tipValue.textContent = row.getAttribute('data-tip-value');
        tipLabel.textContent = row.getAttribute('data-tip-label');
        tip.style.left = Math.max(90, barBox.right - plotBox.left) + 'px';
        tip.style.top = (barBox.top - plotBox.top) + 'px';
        tip.hidden = false;
      });
      row.addEventListener('pointerleave', function () { tip.hidden = true; });
    });
  }

  /* ---------- looping muted clips elsewhere on the page: pause off-screen, resume on return ---------- */
  function initOffscreenPause() {
    if (!hasIO) { return; }
    var videos = toArray(document.querySelectorAll('video[autoplay]'));
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        var video = entry.target;
        if (entry.isIntersecting) {
          if (video.paused && !video.swUserPaused) { playSafe(video); }
        } else if (!video.paused) {
          video.swAutoPaused = true;
          video.pause();
        }
      });
    });
    videos.forEach(function (video) {
      video.addEventListener('pause', function () {
        if (video.swAutoPaused) { video.swAutoPaused = false; } else if (!video.ended) { video.swUserPaused = true; }
      });
      video.addEventListener('play', function () { video.swUserPaused = false; });
      observer.observe(video);
    });
  }

  /* ---------- controllability DoF selector (unchanged behaviour) ---------- */
  function initDofSelectors() {
    toArray(document.querySelectorAll('[data-dof-case]')).forEach(function (caseElement) {
      var video = caseElement.querySelector('[data-dof-video]');
      var activeLabel = caseElement.querySelector('[data-active-dof]');
      var buttons = toArray(caseElement.querySelectorAll('[data-dof-button]'));
      if (!video || !activeLabel || !buttons.length) { return; }

      buttons.forEach(function (button) {
        button.addEventListener('click', function () {
          var nextSource = button.getAttribute('data-src');
          buttons.forEach(function (other) {
            var selected = other === button;
            other.classList.toggle('is-active', selected);
            other.setAttribute('aria-pressed', String(selected));
          });
          activeLabel.textContent = button.getAttribute('data-label');
          if (video.getAttribute('src') === nextSource) { return; }
          video.setAttribute('src', nextSource);
          video.load();
          playSafe(video);
        });
      });
    });
  }

  /* ---------- BibTeX copy button ---------- */
  function initCopyCitation() {
    var button = document.querySelector('[data-copy-citation]');
    var code = document.querySelector('.citation-block code');
    if (!button || !code) { return; }
    var label = button.querySelector('[data-copy-label]');
    var resetTimer = 0;
    button.hidden = false;

    function fallbackCopy(text) {
      var area = document.createElement('textarea');
      area.value = text;
      area.setAttribute('readonly', '');
      area.style.position = 'fixed';
      area.style.opacity = '0';
      document.body.appendChild(area);
      area.select();
      var ok = false;
      try { ok = document.execCommand('copy'); } catch (err) { ok = false; }
      document.body.removeChild(area);
      return ok;
    }

    function done(ok) {
      label.textContent = ok ? 'Copied' : 'Copy Failed';
      button.classList.toggle('is-done', ok);
      window.clearTimeout(resetTimer);
      resetTimer = window.setTimeout(function () {
        label.textContent = 'Copy';
        button.classList.remove('is-done');
      }, 1800);
    }

    button.addEventListener('click', function () {
      var text = code.textContent;
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(function () { done(true); }, function () { done(fallbackCopy(text)); });
      } else {
        done(fallbackCopy(text));
      }
    });
  }

  /* ---------- policy examples gallery ---------- */
  /* A sync group starts its clips together; a clip that finishes early holds its last frame,
     and the whole group restarts once every clip has finished. Tight groups (the three
     equal-length Key Decision clips) also snap followers back onto the first clip. */
  function SyncGroup(element) {
    var self = this;
    this.tight = element.hasAttribute('data-sync-tight');
    this.active = false;
    this.videos = toArray(element.querySelectorAll('video'));
    this.videos.forEach(function (video) {
      video.loop = false;
      video.muted = true;
      video.addEventListener('ended', function () { self.onEnded(); });
      video.addEventListener('error', function () { video.swFailed = true; self.onEnded(); });
    });
    if (this.tight && this.videos.length > 1) {
      this.videos[0].addEventListener('timeupdate', function () { self.correct(); });
    }
  }

  SyncGroup.prototype.usable = function () {
    return this.videos.filter(function (video) { return !video.swFailed; });
  };

  SyncGroup.prototype.allDone = function () {
    var list = this.usable();
    return list.length > 0 && list.every(function (video) { return video.ended; });
  };

  SyncGroup.prototype.play = function () {
    this.active = true;
    if (this.allDone()) { this.restart(); return; }
    this.usable().forEach(function (video) { if (!video.ended) { playSafe(video); } });
  };

  SyncGroup.prototype.pause = function () {
    this.active = false;
    this.videos.forEach(function (video) { if (!video.paused) { video.pause(); } });
  };

  SyncGroup.prototype.onEnded = function () {
    if (this.active && this.allDone()) { this.restart(); }
  };

  SyncGroup.prototype.restart = function () {
    var active = this.active;
    this.usable().forEach(function (video) {
      try { video.currentTime = 0; } catch (err) { /* not seekable yet */ }
      if (active) { playSafe(video); }
    });
  };

  SyncGroup.prototype.seek = function (time) {
    var active = this.active;
    this.usable().forEach(function (video) {
      var end = isFinite(video.duration) ? Math.max(0, video.duration - 0.05) : time;
      try { video.currentTime = Math.min(time, end); } catch (err) { /* not seekable yet */ }
      if (active && time < end) { playSafe(video); }
    });
  };

  SyncGroup.prototype.correct = function () {
    var lead = this.videos[0];
    if (lead.paused || lead.seeking || lead.swFailed) { return; }
    for (var i = 1; i < this.videos.length; i += 1) {
      var follower = this.videos[i];
      if (follower.swFailed || follower.paused || follower.seeking || follower.ended) { continue; }
      if (Math.abs(follower.currentTime - lead.currentTime) > 0.12 && lead.currentTime < (follower.duration || Infinity)) {
        follower.currentTime = lead.currentTime;
      }
    }
  };

  /* Timeline under the With SyncWorld clip: dots = moments SyncWorld was asked, ringed dot = key decision. */
  function makeTimeline(card, outcomeGroup, ensureLoaded) {
    var wrap = card.querySelector('[data-pex-timeline]');
    var video = card.querySelector('video[data-pex-with]');
    if (!wrap || !video) { return null; }
    var track = wrap.querySelector('[data-pex-track]');
    var head = wrap.querySelector('.pex-timeline__head');
    var progress = wrap.querySelector('.pex-timeline__progress');
    var dots = toArray(wrap.querySelectorAll('[data-time]'));
    var keyTime = parseFloat(wrap.getAttribute('data-key-time'));
    var fallbackDuration = parseFloat(wrap.getAttribute('data-duration')) || 0;
    var frame = 0;
    var running = false;

    function duration() {
      return isFinite(video.duration) && video.duration > 0 ? video.duration : fallbackDuration;
    }

    function place() {
      var d = duration();
      if (!d) { return; }
      dots.forEach(function (dot) {
        dot.style.left = Math.min(100, (parseFloat(dot.getAttribute('data-time')) / d) * 100).toFixed(2) + '%';
      });
    }

    function render() {
      var d = duration();
      var t = video.currentTime || 0;
      var pct = d ? Math.min(100, (t / d) * 100) : 0;
      head.style.left = pct + '%';
      progress.style.width = pct + '%';
      dots.forEach(function (dot) {
        dot.classList.toggle('is-passed', t + 0.03 >= parseFloat(dot.getAttribute('data-time')));
      });
      card.classList.toggle('is-key-now', isFinite(keyTime) && t >= keyTime && t < keyTime + 1.6);
    }

    function tick() {
      render();
      frame = running ? window.requestAnimationFrame(tick) : 0;
    }

    function seek(time) {
      ensureLoaded();
      if (outcomeGroup) { outcomeGroup.seek(time); } else { video.currentTime = time; }
      render();
    }

    video.addEventListener('loadedmetadata', function () { place(); render(); });
    video.addEventListener('seeked', render);
    dots.forEach(function (dot) {
      dot.addEventListener('click', function (event) {
        event.stopPropagation();
        seek(parseFloat(dot.getAttribute('data-time')));
      });
    });
    track.addEventListener('click', function (event) {
      var box = track.getBoundingClientRect();
      var fraction = Math.max(0, Math.min(1, (event.clientX - box.left) / box.width));
      seek(fraction * duration());
    });

    return {
      setRunning: function (on) {
        running = on;
        if (on && !frame) { frame = window.requestAnimationFrame(tick); }
        if (!on) { render(); }
      }
    };
  }

  function makeCard(card) {
    var groupElements = toArray(card.querySelectorAll('[data-sync-group]'));
    var groups = groupElements.map(function (el) { return new SyncGroup(el); });
    var outcomeGroup = null;
    groupElements.forEach(function (el, i) {
      if (el.getAttribute('data-sync-group') === 'outcome') { outcomeGroup = groups[i]; }
    });
    var toggle = card.querySelector('[data-pex-toggle]');
    var loaded = false;
    var visible = false;
    var userPaused = reducedMotion();
    var timeline = null;

    function load() {
      if (loaded) { return; }
      loaded = true;
      toArray(card.querySelectorAll('video[data-src]')).forEach(function (video) {
        var poster = video.getAttribute('data-poster');
        if (poster) { video.setAttribute('poster', poster); }
        video.preload = userPaused ? 'metadata' : 'auto';
        video.setAttribute('src', video.getAttribute('data-src'));
        video.removeAttribute('data-src');
      });
    }

    function sync() {
      var playing = loaded && visible && !userPaused;
      groups.forEach(function (group) { if (playing) { group.play(); } else { group.pause(); } });
      card.classList.toggle('is-paused', userPaused);
      if (toggle) {
        toggle.setAttribute('aria-label', userPaused ? 'Play this example' : 'Pause this example');
      }
      if (timeline) { timeline.setRunning(playing); }
    }

    function flip() {
      userPaused = !userPaused;
      if (!userPaused) { load(); }
      sync();
    }

    timeline = makeTimeline(card, outcomeGroup, load);
    if (toggle) { toggle.addEventListener('click', flip); }
    toArray(card.querySelectorAll('.pex-frame video')).forEach(function (video) {
      video.addEventListener('click', flip);
    });
    sync();

    return {
      load: load,
      setVisible: function (on) {
        visible = on;
        if (on) { load(); }
        sync();
      }
    };
  }

  function initGallery() {
    var root = document.querySelector('[data-pex]');
    if (!root) { return; }
    var cards = toArray(root.querySelectorAll('[data-pex-card]'));
    var controllers = cards.map(makeCard);
    var pills = toArray(root.querySelectorAll('[data-pex-filter]'));

    pills.forEach(function (pill) {
      pill.addEventListener('click', function () {
        var filter = pill.getAttribute('data-pex-filter');
        pills.forEach(function (other) {
          var on = other === pill;
          other.classList.toggle('is-active', on);
          other.setAttribute('aria-pressed', String(on));
        });
        cards.forEach(function (card, i) {
          var show = filter === 'all' || card.getAttribute('data-policy') === filter;
          card.hidden = !show;
          if (!show) { controllers[i].setVisible(false); }
        });
      });
    });

    if (!hasIO) {
      controllers.forEach(function (controller) { controller.setVisible(true); });
      return;
    }
    var nearObserver = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          controllers[cards.indexOf(entry.target)].load();
          nearObserver.unobserve(entry.target);
        }
      });
    }, { rootMargin: '900px 0px' });
    var viewObserver = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        var controller = controllers[cards.indexOf(entry.target)];
        if (!entry.isIntersecting) { controller.setVisible(false); } else if (entry.intersectionRatio >= 0.15) { controller.setVisible(true); }
      });
    }, { threshold: [0, 0.15] });
    cards.forEach(function (card) {
      nearObserver.observe(card);
      viewObserver.observe(card);
    });
  }

  function init() {
    initSectionNav();
    initReveal();
    initHeroVideo();
    initLightbox();
    initResultsChart();
    initOffscreenPause();
    initDofSelectors();
    initCopyCitation();
    initGallery();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
}());
