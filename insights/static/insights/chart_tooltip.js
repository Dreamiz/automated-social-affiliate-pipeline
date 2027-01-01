/* Render outside the canvas so long labels are never clipped by chart bounds. */
window.addEventListener('DOMContentLoaded', () => {
  if (!window.Chart) return;
  let popup;
  Chart.defaults.plugins.tooltip.enabled = false;
  Chart.defaults.plugins.tooltip.external = ({chart, tooltip}) => {
    if (!popup) {
      popup = document.createElement('div');
      popup.className = 'chart-tooltip';
      popup.setAttribute('aria-hidden', 'true');
      document.body.appendChild(popup);
    }
    if (!tooltip.opacity) { popup.hidden = true; return; }
    popup.replaceChildren();
    for (const title of tooltip.title || []) {
      const heading = document.createElement('div');
      heading.className = 'chart-tooltip-title';
      heading.textContent = title;
      popup.appendChild(heading);
    }
    (tooltip.body || []).forEach((body, index) => {
      for (const line of body.lines) {
        const row = document.createElement('div');
        row.className = 'chart-tooltip-line';
        const dot = document.createElement('span');
        dot.className = 'chart-tooltip-dot';
        dot.style.backgroundColor = tooltip.labelColors[index]?.backgroundColor || '#8290a3';
        const text = document.createElement('span');
        text.textContent = line;
        row.append(dot, text);
        popup.appendChild(row);
      }
    });
    popup.hidden = false;
    const rect = chart.canvas.getBoundingClientRect();
    const margin = 12;
    const x = rect.left + tooltip.caretX;
    const y = rect.top + tooltip.caretY;
    // Prefer the right of the pointer; flip to its left when space is tight.
    const preferredLeft = x + 14 + popup.offsetWidth <= window.innerWidth - margin
      ? x + 14 : x - popup.offsetWidth - 14;
    const left = Math.max(margin, Math.min(preferredLeft, window.innerWidth - popup.offsetWidth - margin));
    const preferredTop = y - popup.offsetHeight - 12 >= margin ? y - popup.offsetHeight - 12 : y + 12;
    const top = Math.max(margin, Math.min(preferredTop, window.innerHeight - popup.offsetHeight - margin));
    popup.style.left = `${left}px`;
    popup.style.top = `${top}px`;
  };
});
