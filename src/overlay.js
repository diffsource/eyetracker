const dot = document.getElementById('dot');
let hideTimer = 0;

window.api.onGaze((pt) => {
  clearTimeout(hideTimer);
  if (!pt) {
    dot.style.opacity = '0';
    return;
  }
  dot.style.transform = `translate(${pt[0]}px, ${pt[1]}px)`;
  dot.style.opacity = '1';
  hideTimer = setTimeout(() => (dot.style.opacity = '0'), 500);
});
