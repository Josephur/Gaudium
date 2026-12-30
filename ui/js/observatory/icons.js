// The observatory's icons.
//
// All paths use the same 24 px coordinate space.
const paths = {
  inspect:'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0M16 16l5 5M7 13v-2m3.5 2V7m3.5 6V9',
  info:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 11v5M12 7h.01',
  close:'M6 6l12 12M6 18 18 6',
  file:'M7 6 1 12l6 6M17 6l6 6-6 6M14 3l-4 18',
  export:'M12 2v14m-5-5 5 5 5-5M3 16v5h18v-5',
  layers:'m2 7 10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5',
  speed:'M2 15a10 10 0 1 1 20 0c0 2-1 4-2 5H4c-1-1-2-3-2-5ZM12 14l4-5M6 11l.01 0M12 8v.01M18 14h.01',
  bars:'M4 20v-6m5 6V9m5 11V4m5 16V8',
  down:'m6 9 6 6 6-6',
  clock:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 6v6l4 2',
  orbit:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 1v4m0 14v4M1 12h4m14 0h4',
  reset:'M3 11a9 9 0 0 1 16-5l2 3m0-5v5h-5M21 13a9 9 0 0 1-16 5l-2-3m0 5v-5h5',
  plus:'M12 5v14M5 12h14',
  minus:'M5 12h14',
  expand:'M3 9V3h6m6 0h6v6m0 6v6h-6M9 21H3v-6',
  left:'M20 12H4m7-7-7 7 7 7',
  right:'M4 12h16m-7-7 7 7-7 7',
  swap:'M3 7h17l-4-4m5 14H4l4 4',
  first:'M5 4v16H4V4Zm15 0L8 12l12 8Z',
  back:'M19 4 6 12l13 8Z',
  play:'M6 3v18l14-9Z',
  forward:'M5 4v16l13-8Z',
  last:'M20 4v16h-1V4ZM4 4v16l12-8Z',
  pause:'M6 4h3v16H6Zm9 0h3v16h-3Z',
};
export function icon(element, name) {
  // Names only come from the static controls above.
  if (element.firstChild && element.dataset.icon === name) return;
  const fill = ['first','last','play','pause','forward','back'].includes(name);
  element.dataset.icon = name;
  element.innerHTML = `<svg aria-hidden="true" viewBox="0 0 24 24"><path d="${paths[name]}"${fill ? ' fill="currentColor"' : ''}/></svg>`;
}
