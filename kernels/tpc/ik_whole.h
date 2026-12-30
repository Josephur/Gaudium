// The points of a box of gaudium_ik_softmax (-DHEADS) that lie in the chunks 0 .. whole - 1, where point pp = (row G + g) nch + ch.
// Plain integer C over the names ch, g, row, todo, nch, G and whole of the place that uses it: the simulator check compiles it too and
// walks every small box.
// How many there are among the points start .. start + size - 1.
#define WHOLE_POINTS(start_, size_) ((((start_) + (size_)) / nch - (start_) / nch) * whole \
    + s_i32_min(((start_) + (size_)) % nch, whole) - s_i32_min((start_) % nch, whole))
// From the box's first point to the first such one.
#define WHOLE_FIRST { if (ch >= whole) { ch = 0; if (++g == G) { g = 0; ++row; } } }
// The point at hand as its row and block of chunks, and on to the next one.
// TODO(rusty-bends-overhaul): from WHOLE_FIRST on, WHOLE_POINTS times PICK gives each such point of the box once, in order, and no other.
#define PICK(r_, b_) { r_ = row; b_ = ch * G + g; --todo; ++ch; const bool _g = ch >= whole; ch = _g ? 0 : ch; g += _g; \
    const bool _r = g >= G; g = _r ? 0 : g; row += _r; }
