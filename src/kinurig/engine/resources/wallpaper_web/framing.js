// Keep one camera for a performance. Extra width in a landscape viewport
// already accommodates movement without reducing the character's height.
export function fullBodyZoom(width, height, viewportWidth, viewportHeight, frame, preferred=1) {
  if (!frame?.bounds || viewportWidth <= 0 || viewportHeight <= 0) return preferred;
  const [left, top, right, bottom] = frame.bounds;
  const spanX = 2 * Math.max(width / 2 - left, right - width / 2);
  const spanY = 2 * Math.max(height / 2 - top, bottom - height / 2);
  if (!(spanX > 0 && spanY > 0)) return preferred;
  const neutralFit = Math.min(viewportWidth / width, viewportHeight / height);
  const motionFit = 0.97 * Math.min(viewportWidth / spanX, viewportHeight / spanY);
  return Math.min(preferred, motionFit / neutralFit);
}
