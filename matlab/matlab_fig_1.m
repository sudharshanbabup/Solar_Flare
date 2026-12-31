function matlab_fig_1(ddir, odir)
% matlab_fig_1: MATLAB "Fig. 2d" style. One JSON per panel -> one vector PDF.
% Usage: matlab_fig_1            (reads ./data/*.json, writes ./figures/*.pdf)
%        matlab_fig_1(ddir, odir)
here = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(ddir); ddir = fullfile(here, 'data'); end
if nargin < 2 || isempty(odir); odir = fullfile(here, 'figures'); end
if ~exist(odir, 'dir'); mkdir(odir); end
files = dir(fullfile(ddir, '*.json'));
for k = 1:numel(files)
    S = jsondecode(fileread(fullfile(ddir, files(k).name)));
    draw_panel(S, odir);
end
fprintf('matlab_fig_1: wrote %d panel(s) to %s\n', numel(files), odir);
end

% ------------------------------------------------------------------------
function draw_panel(S, odir)
isOct = exist('OCTAVE_VERSION', 'builtin') > 0;
FN = pick_font(isOct);
lay = getf(S, 'layout', 'col');
% layout: [width height axisFont legendFont] in inches / pt
L = struct('col', [3.50 2.55 8 7], 'pair', [3.45 2.50 8 7], ...
           'trio', [2.36 2.10 7.5 6.5], 'quad', [1.77 1.90 7 6]);
p = L.(lay);
W = getf(S, 'width_in', p(1)); H = getf(S, 'height_in', p(2));
AFS = getf(S, 'font_pt', p(3)); LFS = getf(S, 'legend_pt', p(4));
sc = AFS / 8;                                   % shrink marks with font
LW = 1.5 * max(sc, 0.85); LWP = LW + 0.3; MS = 5 * max(sc, 0.85);
GREY = [0.40 0.40 0.40];
PAL = [0.000 0.447 0.698; 0.835 0.369 0.000; 0.000 0.620 0.451;
       0.482 0.196 0.580; 0.800 0.475 0.655; 0.902 0.624 0.000;
       0.337 0.706 0.914; 0.350 0.350 0.350];
MK = {'o', 's', 'd', '^', 'v', 'p', '>', 'h'};
LS = {'-', '--', '-.', ':', '-', '--', '-.', ':'};

fig = figure('Units', 'inches', 'Position', [1 1 W H], 'Color', 'w', ...
             'Visible', 'off', 'PaperUnits', 'inches', ...
             'PaperSize', [W H], 'PaperPosition', [0 0 W H]);
ax = axes('Parent', fig); hold(ax, 'on');
set(ax, 'FontName', FN, 'FontSize', AFS, 'LineWidth', 0.6, 'Box', 'on', ...
        'TickDir', 'in', 'Layer', 'top', 'XColor', 'k', 'YColor', 'k');
grid(ax, 'on');
try; set(ax, 'GridColor', [0.15 0.15 0.15], 'GridAlpha', 0.15, ...
             'MinorGridAlpha', 0.05); catch; end
try; set(ax, 'TickLength', [0.018 0.018]); catch; end
set_scales(ax, S);

series = S.series; if isstruct(series); series = num2cell(series); end
h = []; labs = {}; deferred = {}; nb = 0;
reg = struct('id', {}, 'label', {}, 'x', {}, 'y', {}, 'c', {});
for i = 1:numel(series)
    s = series{i};
    kind = getf(s, 'kind', 'line');
    isProp = logical(getf(s, 'proposed', false));
    if ~any(strcmp(kind, {'ref', 'hline', 'vline', 'band'})); nb = nb + 1; end
    j = mod(max(nb, 1) - 1, size(PAL, 1)) + 1;
    c  = getf(s, 'color', PAL(j, :)); c = c(:)';
    mk = getf(s, 'marker', MK{j}); ls = getf(s, 'line', LS{j});
    if isempty(mk); mk = 'none'; end
    mfc = c; if getf(s, 'open', false); mfc = 'w'; end
    ms = MS; if any(strcmp(mk, {'d', '^', 'v', 'p', 'h', '>', '<'})); ms = MS + 0.8; end
    lw = LW; if isProp; lw = LWP; end
    hh = [];
    switch kind
        case 'line'
            hh = plot(ax, s.x, s.y, 'Color', c, 'LineStyle', ls, 'Marker', mk, ...
                'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', mfc, ...
                'MarkerEdgeColor', c);
        case 'errorbar'
            lo = getf(s, 'err_lo', getf(s, 'err', []));
            hi = getf(s, 'err_hi', getf(s, 'err', []));
            hh = errorbar(ax, s.x, s.y, lo, hi);
            set(hh, 'Color', c, 'LineStyle', ls, 'Marker', mk, 'LineWidth', lw, ...
                'MarkerSize', ms, 'MarkerFaceColor', mfc, 'MarkerEdgeColor', c);
            try; set(hh, 'CapSize', 3); catch; end
        case 'band'
            hh = fill(ax, [s.x(:); flipud(s.x(:))], [s.lo(:); flipud(s.hi(:))], c, ...
                'EdgeColor', 'none', 'FaceAlpha', getf(s, 'alpha', 0.15));
            s.label = '';
        case 'ref'          % dotted grey guide (O(N), bound, ...)
            cr = getf(s, 'color', GREY); cr = cr(:)';
            hh = plot(ax, s.x, s.y, 'Color', cr, 'LineStyle', getf(s, 'line', ':'), ...
                'LineWidth', 1.1 * max(sc, 0.85), 'Marker', 'none');
        case 'bar'
            hh = bar(ax, s.x, s.y, getf(s, 'width', 0.7), 'FaceColor', c, ...
                'EdgeColor', 'k', 'LineWidth', 0.5);
        case {'hline', 'vline'}
            deferred{end + 1} = s; %#ok<AGROW>
            continue;
    end
    if ~isempty(getf(s, 'label', ''))
        h(end + 1) = hh(1); labs{end + 1} = s.label; %#ok<AGROW>
    end
    if any(strcmp(kind, {'line', 'errorbar', 'bar'}))   % for gain marks
        reg(end + 1) = struct('id', getf(s, 'id', getf(s, 'label', '')), ...
            'label', getf(s, 'label', ''), 'x', s.x(:)', 'y', s.y(:)', 'c', c); %#ok<AGROW>
    end
end
if ~isfield(S, 'xlim'); xl = xlim(ax); xlim(ax, xl); end
if ~isfield(S, 'ylim')                % make room for horizontal solver lines
    yl = ylim(ax);
    for i = 1:numel(deferred)
        if strcmp(deferred{i}.kind, 'hline')
            yv = deferred{i}.y; yl = [min(yl(1), yv), max(yl(2), yv)];
            if strcmp(get(ax, 'YScale'), 'log'); yl = yl .* [0.9 1.1];
            else; yl = yl + [-0.03 0.03] * diff(yl); end
        end
    end
    ylim(ax, yl);
end
for i = 1:numel(deferred)            % solver / optimum lines across the axis
    s = deferred{i};
    c = getf(s, 'color', GREY); c = c(:)';
    if strcmp(s.kind, 'hline')
        hh = plot(ax, xlim(ax), [s.y s.y], 'Color', c, 'LineStyle', getf(s, 'line', '--'), ...
                  'LineWidth', 1.4 * max(sc, 0.85));
    else
        hh = plot(ax, [s.x s.x], ylim(ax), 'Color', c, 'LineStyle', getf(s, 'line', ':'), ...
                  'LineWidth', 1.1 * max(sc, 0.85), 'Tag', 'vline');
    end
    if ~isempty(getf(s, 'label', ''))
        h(end + 1) = hh; labs{end + 1} = s.label; %#ok<AGROW>
    end
end
xlabel(ax, getf(S, 'xlabel', ''), 'FontName', FN, 'FontSize', AFS);
ylabel(ax, getf(S, 'ylabel', ''), 'FontName', FN, 'FontSize', AFS);
if isfield(S, 'annotations')
    A = S.annotations; if isstruct(A); A = num2cell(A); end
    for i = 1:numel(A)
        a = A{i}; ca = getf(a, 'color', GREY);
        fa = 'normal'; if getf(a, 'italic', true); fa = 'italic'; end
        text(ax, a.x, a.y, a.text, 'FontName', FN, 'FontSize', AFS - 0.5, ...
             'Color', ca(:)', 'FontAngle', fa, 'Interpreter', 'tex', ...
             'HorizontalAlignment', getf(a, 'halign', 'center'));
    end
end
fit_margins(fig, ax, S, W, H);
GS = struct('FN', FN, 'AFS', AFS, 'sc', max(sc, 0.85), 'W', W, 'H', H, 'grey', GREY);
draw_gains(ax, S, reg, GS);                    % gain marks count as occupied
if isfield(S, 'inset'); set(ax, 'UserData', getf(S.inset, 'pos', [0.55 0.55 0.4 0.4])); end
if ~isempty(h)
    lg = legend(ax, h, labs, 'Location', 'northeast');
    set(lg, 'FontSize', LFS, 'FontName', FN, 'Interpreter', 'tex');
    try; set(lg, 'AutoUpdate', 'off'); catch; end   % later marks stay out
    try; set(lg, 'Box', 'on', 'Color', 'w', 'EdgeColor', 'k', 'LineWidth', 0.5); catch; end
    try; set(lg, 'ItemTokenSize', [15 * max(sc, 0.85), 8]); catch; end
    nc = getf(S, 'legend_cols', 1);
    if nc > 1; try; set(lg, 'NumColumns', nc); catch; end; end
    fit_legend(ax, lg, getf(S, 'legend', 'auto'), logical(getf(S, 'lock_ylim', false)));
end
stretch_vlines(ax);
if isfield(S, 'gains')               % redraw against the final axis limits
    delete(findobj(ax, 'Tag', 'gain')); draw_gains(ax, S, reg, GS);
end
tick_format(ax, S);
if isfield(S, 'inset'); draw_inset(fig, ax, S.inset, GS); end
fn = fullfile(odir, [S.name '.pdf']);
try; print(fig, fn, '-dpdf', '-vector'); catch; print(fig, fn, '-dpdf', '-painters'); end
if getf(S, 'png', false); print(fig, fullfile(odir, [S.name '.png']), '-dpng', '-r600'); end
close(fig); fprintf('  %s\n', S.name);
end

% ------------------------------------------------------------------------
function fit_margins(fig, ax, S, W, H)
% Fixed inch margins so every panel of a row has the same plot box; grow only
% if a tick label or axis label would be clipped.
m = getf(S, 'margins_in', [0.46 0.40 0.10 0.08]); m = m(:)';
set(ax, 'Units', 'inches');
for it = 1:3
    set(ax, 'Position', [m(1) m(2) W - m(1) - m(3) H - m(2) - m(4)]);
    drawnow;
    try; ti = get(ax, 'TightInset'); catch; break; end
    need = max(m, ti + 0.02);
    if all(need <= m + 1e-3); break; end
    m = need;
end
set(ax, 'Units', 'normalized');
set(fig, 'PaperPosition', [0 0 W H]);
end

function fit_legend(ax, lg, pref, lock)
% Put the legend in the emptiest corner; if every corner overlaps data, add
% headroom on the legend side until the legend sits fully inside, clear of data.
if strcmp(pref, 'auto')
    cand = {'northeast', 'northwest', 'southwest', 'southeast', 'north', 'south'};
else
    cand = {pref};
end
best = inf; bestc = cand{1};
for k = 1:numel(cand)
    set(lg, 'Location', cand{k}); drawnow;
    n = overlap(ax, lg);
    if n < best; best = n; bestc = cand{k}; end
    if n == 0; break; end
end
set(lg, 'Location', bestc); drawnow;
if lock; return; end
it = 0;
while overlap(ax, lg) > 0 && it < 10
    yl = ylim(ax); up = ~isempty(strfind(bestc, 'north'));
    if strcmp(get(ax, 'YScale'), 'log')
        r = 0.12 * log10(yl(2) / yl(1));
        if up; yl(2) = yl(2) * 10^r; else; yl(1) = yl(1) / 10^r; end
    else
        r = 0.12 * diff(yl);
        if up; yl(2) = yl(2) + r; else; yl(1) = yl(1) - r; end
    end
    ylim(ax, yl); set(lg, 'Location', bestc); drawnow; it = it + 1;
end
if it > 0; fprintf('    legend: added headroom (%d step(s))\n', it); end
end

function n = overlap(ax, lg)
% Count densified data samples (normalised axis units) under the legend box.
ap = get(ax, 'Position'); lp = get(lg, 'Position');
b = [(lp(1) - ap(1)) / ap(3), (lp(2) - ap(2)) / ap(4), lp(3) / ap(3), lp(4) / ap(4)];
pad = 0.035; n = 0;
r = get(ax, 'UserData');            % zoom inset box (normalised axis units)
if isnumeric(r) && numel(r) == 4 && ...
   b(1) < r(1) + r(3) + pad && r(1) < b(1) + b(3) + pad && ...
   b(2) < r(2) + r(4) + pad && r(2) < b(2) + b(4) + pad
    n = n + 100;
end
hl = findobj(ax, '-property', 'YData');
ht = findobj(ax, 'Type', 'text');
for i = 1:numel(ht)                 % annotations count as occupied space
    try
        set(ht(i), 'Units', 'normalized'); e = get(ht(i), 'Extent'); set(ht(i), 'Units', 'data');
        [U, V] = meshgrid(linspace(e(1), e(1) + e(3), 4), linspace(e(2), e(2) + e(4), 3));
        n = n + sum(U(:) > b(1) - pad & U(:) < b(1) + b(3) + pad & ...
                    V(:) > b(2) - pad & V(:) < b(2) + b(4) + pad);
    catch
    end
end
for i = 1:numel(hl)
    if strcmp(get(hl(i), 'Type'), 'text'); continue; end
    x = double(get(hl(i), 'XData')); y = double(get(hl(i), 'YData'));
    x = x(:); y = y(:); if numel(x) ~= numel(y) || isempty(x); continue; end
    u = nrm(x, xlim(ax), get(ax, 'XScale'), get(ax, 'XDir'));
    v = nrm(y, ylim(ax), get(ax, 'YScale'), get(ax, 'YDir'));
    if numel(u) > 1
        t = linspace(0, 1, 25);
        U = []; V = [];
        for q = 1:numel(u) - 1
            U = [U, u(q) + t * (u(q + 1) - u(q))]; %#ok<AGROW>
            V = [V, v(q) + t * (v(q + 1) - v(q))]; %#ok<AGROW>
        end
        u = U; v = V;
    end
    in = u > b(1) - pad & u < b(1) + b(3) + pad & v > b(2) - pad & v < b(2) + b(4) + pad;
    n = n + sum(in(:));
end
end

% ------------------------------------------------------------------------
function draw_gains(ax, S, reg, G)
% Gain marks that point at the improvement of the proposed method:
%   xgap    horizontal double arrow at a target level (e.g. "1.3 dB" at FER 1e-2)
%   ygap    vertical double arrow at a fixed x (e.g. "+28%", "3.1x", "2.4 dB")
%   ellipse oval around a family of curves (or a cluster) with a label
%   callout text with an arrow pointing at a point / curve
%   fill    light tint between two curves (the whole gain region)
if ~isfield(S, 'gains'); return; end
GG = S.gains; if isstruct(GG); GG = num2cell(GG); end
set(ax, 'Units', 'inches'); ap = get(ax, 'Position'); set(ax, 'Units', 'normalized');
G.aw = ap(3); G.ah = ap(4);                         % plot box in inches
for k = 1:numel(GG)
    g = GG{k}; t = getf(g, 'type', 'xgap');
    try
        switch t
            case 'xgap';    gain_gap(ax, g, reg, G, 'x');
            case 'ygap';    gain_gap(ax, g, reg, G, 'y');
            case 'ellipse'; gain_ellipse(ax, g, reg, G);
            case 'callout'; gain_callout(ax, g, G);
            case 'fill';    gain_fill(ax, g, reg);
        end
    catch err
        fprintf('    gain %d (%s) skipped: %s\n', k, t, err.message);
    end
end
end

function gain_gap(ax, g, reg, G, dirn)
A = find_series(reg, g.from); B = find_series(reg, g.to);
c = getf(g, 'color', A.c); c = c(:)';
xs = get(ax, 'XScale'); ys = get(ax, 'YScale');
if dirn == 'x'                                       % same y, different x
    yt = g.at;
    xa = cross_x(A, yt, xs, ys); xb = cross_x(B, yt, xs, ys);
    p1 = [xa yt]; p2 = [xb yt];
    val = abs(xb - xa); if strcmp(xs, 'log'); val = max(xa, xb) / min(xa, xb); end
    fmt = getf(g, 'fmt', '%.1f dB');
    if getf(g, 'guide', true)                         % dotted target level
        plot(ax, xlim(ax), [yt yt], ':', 'Color', [0.55 0.55 0.55], ...
             'LineWidth', 0.6, 'Tag', 'gain');
    end
    pos = getf(g, 'pos', 'above');
else                                                 % same x, different y
    xt = g.at;
    ya = interp_y(A, xt, xs, ys); yb = interp_y(B, xt, xs, ys);
    p1 = [xt ya]; p2 = [xt yb];
    switch getf(g, 'unit', 'diff')
        case 'ratio';   val = ya / yb; dfmt = '%.1f\\times';
        case 'percent'; val = 100 * (ya - yb) / abs(yb); dfmt = '+%.0f%%';
        case 'db';      val = 10 * log10(ya / yb); dfmt = '%.1f dB';
        otherwise;      val = abs(ya - yb); dfmt = '%.2g';
    end
    fmt = getf(g, 'fmt', dfmt);
    pos = getf(g, 'pos', 'right');
end
txt = getf(g, 'text', sprintf(fmt, val));
draw_arrow(ax, p1, p2, c, getf(g, 'arrow', 'both'), G);
place_label(ax, p1, p2, txt, c, pos, getf(g, 'bold', true), G);
end

function gain_ellipse(ax, g, reg, G)
c = getf(g, 'color', [0.15 0.15 0.15]); c = c(:)';
if isfield(g, 'members')                              % wrap curves at x = at
    m = g.members; if ischar(m); m = {m}; end
    v = zeros(1, numel(m));
    for i = 1:numel(m)
        v(i) = to_n(ax, interp_y(find_series(reg, m{i}), g.at, ...
               get(ax, 'XScale'), get(ax, 'YScale')), 'y');
    end
    cu = to_n(ax, g.at, 'x'); cv = (min(v) + max(v)) / 2;
    rv = (max(v) - min(v)) / 2 + getf(g, 'pad', 0.05);
    ru = getf(g, 'width', 0.05);
else                                                  % explicit, data centre
    cu = to_n(ax, g.center(1), 'x'); cv = to_n(ax, g.center(2), 'y');
    r = g.radii; ru = r(1); rv = r(2);                % normalised axis units
end
th = linspace(0, 2 * pi, 90); a = getf(g, 'angle', 0) * pi / 180;
ex = ru * G.aw * cos(th); ey = rv * G.ah * sin(th);   % inches, then rotate
u = cu + (ex * cos(a) - ey * sin(a)) / G.aw;
v = cv + (ex * sin(a) + ey * cos(a)) / G.ah;
plot(ax, from_n(ax, u, 'x'), from_n(ax, v, 'y'), '-', 'Color', c, ...
     'LineWidth', getf(g, 'lw', 0.7), 'LineStyle', getf(g, 'line', '-'), 'Tag', 'gain');
if isfield(g, 'text')
    if isfield(g, 'text_at')                          % leader line to label
        tp = [to_n(ax, g.text_at(1), 'x'), to_n(ax, g.text_at(2), 'y')];
        [~, q] = min(((u - tp(1)) * G.aw).^2 + ((v - tp(2)) * G.ah).^2);
        plot(ax, from_n(ax, [u(q) tp(1)], 'x'), from_n(ax, [v(q) tp(2)], 'y'), '-', ...
             'Color', c, 'LineWidth', 0.5, 'Tag', 'gain');
        ha = 'left'; if tp(1) < u(q); ha = 'right'; end
        text(ax, g.text_at(1), g.text_at(2), [' ' g.text ' '], 'FontName', G.FN, ...
             'FontSize', G.AFS - 0.5, 'Color', c, 'Interpreter', 'tex', ...
             'HorizontalAlignment', ha, 'VerticalAlignment', 'middle', 'Tag', 'gain');
    else                                              % label just above the oval
        text(ax, from_n(ax, cu, 'x'), from_n(ax, max(v) + 0.012, 'y'), g.text, ...
             'FontName', G.FN, 'FontSize', G.AFS - 0.5, 'Color', c, ...
             'Interpreter', 'tex', 'HorizontalAlignment', 'center', ...
             'VerticalAlignment', 'bottom', 'Tag', 'gain');
    end
end
end

function gain_callout(ax, g, G)
c = getf(g, 'color', [0.15 0.15 0.15]); c = c(:)';
draw_arrow(ax, g.text_at(:)', g.point(:)', c, 'to', G);
tu = to_n(ax, g.text_at(1), 'x'); pu = to_n(ax, g.point(1), 'x');
ha = 'left'; if pu > tu; ha = 'right'; end      % text grows away from the arrow
fw = 'normal'; if getf(g, 'bold', false); fw = 'bold'; end
text(ax, g.text_at(1), g.text_at(2), [' ' g.text ' '], 'FontName', G.FN, ...
     'FontSize', G.AFS - 0.5, 'Color', c, 'FontWeight', fw, 'Interpreter', 'tex', ...
     'HorizontalAlignment', ha, 'VerticalAlignment', 'middle', 'Tag', 'gain');
end

function gain_fill(ax, g, reg)
A = find_series(reg, g.from); B = find_series(reg, g.to);
c = getf(g, 'color', A.c); c = c(:)';
x = linspace(max(min(A.x), min(B.x)), min(max(A.x), max(B.x)), 80);
xs = get(ax, 'XScale'); ys = get(ax, 'YScale');
if strcmp(xs, 'log'); x = logspace(log10(x(1)), log10(x(end)), 80); end
ya = arrayfun(@(q) interp_y(A, q, xs, ys), x);
yb = arrayfun(@(q) interp_y(B, q, xs, ys), x);
tint = 1 - getf(g, 'alpha', 0.15) * (1 - c);          % opaque tint (prints everywhere)
hp = patch([x fliplr(x)], [ya fliplr(yb)], tint, 'Parent', ax, 'EdgeColor', 'none', 'Tag', 'gain');
ch = get(ax, 'Children'); set(ax, 'Children', [ch(ch ~= hp); hp]);   % send to back
end

function draw_arrow(ax, p1, p2, c, style, G)
% Straight arrow p1 -> p2 in data units, heads drawn in inch space so they
% keep their shape on log axes. style: both | to | bar (dimension line) | none
u = [to_n(ax, p1(1), 'x') to_n(ax, p2(1), 'x')] .* G.aw;
v = [to_n(ax, p1(2), 'y') to_n(ax, p2(2), 'y')] .* G.ah;
L = hypot(diff(u), diff(v)); if L < 1e-6; return; end
d = [diff(u) diff(v)] / L; nrm_ = [-d(2) d(1)];
hl = 0.055 * G.sc; hw = 0.022 * G.sc;                  % head length / half width
hb = any(strcmp(style, {'both'})); he = any(strcmp(style, {'both', 'to'}));
s0 = [u(1) v(1)] + hb * hl * d; s1 = [u(2) v(2)] - he * hl * d;
in2d(ax, [s0(1) s1(1)], [s0(2) s1(2)], G, c, 'line');
if he; P = [u(2) v(2)]; in2d(ax, [P(1), P(1) - hl*d(1) + hw*nrm_(1), P(1) - hl*d(1) - hw*nrm_(1)], ...
                              [P(2), P(2) - hl*d(2) + hw*nrm_(2), P(2) - hl*d(2) - hw*nrm_(2)], G, c, 'patch'); end
if hb; P = [u(1) v(1)]; in2d(ax, [P(1), P(1) + hl*d(1) + hw*nrm_(1), P(1) + hl*d(1) - hw*nrm_(1)], ...
                              [P(2), P(2) + hl*d(2) + hw*nrm_(2), P(2) + hl*d(2) - hw*nrm_(2)], G, c, 'patch'); end
if strcmp(style, 'bar')                                % |<-->| end ticks
    for P = {[u(1) v(1)], [u(2) v(2)]}
        q = P{1}; in2d(ax, q(1) + [-1 1] * 1.5 * hw * nrm_(1), q(2) + [-1 1] * 1.5 * hw * nrm_(2), G, c, 'line');
    end
end
end

function in2d(ax, ui, vi, G, c, what)
x = from_n(ax, ui / G.aw, 'x'); y = from_n(ax, vi / G.ah, 'y');
if strcmp(what, 'line')
    plot(ax, x, y, '-', 'Color', c, 'LineWidth', 0.9 * G.sc, 'Tag', 'gain');
else
    patch(x, y, c, 'Parent', ax, 'EdgeColor', c, 'LineWidth', 0.3, 'Tag', 'gain');
end
end

function place_label(ax, p1, p2, txt, c, pos, bold, G)
m = [(to_n(ax, p1(1), 'x') + to_n(ax, p2(1), 'x')) / 2, ...
     (to_n(ax, p1(2), 'y') + to_n(ax, p2(2), 'y')) / 2];
lo = [min(to_n(ax, [p1(1) p2(1)], 'x')) min(to_n(ax, [p1(2) p2(2)], 'y'))];
hi = [max(to_n(ax, [p1(1) p2(1)], 'x')) max(to_n(ax, [p1(2) p2(2)], 'y'))];
gx = 0.025 / G.aw; gy = 0.025 / G.ah;                 % ~0.025 in gap
switch pos
    case 'above'; q = [m(1) hi(2) + gy]; ha = 'center'; va = 'bottom';
    case 'below'; q = [m(1) lo(2) - gy]; ha = 'center'; va = 'top';
    case 'left';  q = [lo(1) - gx m(2)]; ha = 'right';  va = 'middle';
    otherwise;    q = [hi(1) + gx m(2)]; ha = 'left';   va = 'middle';
end
fw = 'normal'; if bold; fw = 'bold'; end
text(ax, from_n(ax, q(1), 'x'), from_n(ax, q(2), 'y'), txt, 'FontName', G.FN, ...
     'FontSize', G.AFS - 0.5, 'Color', c, 'FontWeight', fw, 'Interpreter', 'tex', ...
     'HorizontalAlignment', ha, 'VerticalAlignment', va, 'Tag', 'gain');
end

function draw_inset(fig, ax, I, G)
% Zoomed inset: dashed box on the main axes + a small copy of the curves.
xl = I.xlim(:)'; yl = I.ylim(:)'; p = getf(I, 'pos', [0.55 0.55 0.4 0.4]);
plot(ax, xl([1 2 2 1 1]), yl([1 1 2 2 1]), '--', 'Color', [0.3 0.3 0.3], 'LineWidth', 0.5);
ap = get(ax, 'Position');
ai = axes('Parent', fig, 'Position', [ap(1) + p(1) * ap(3), ap(2) + p(2) * ap(4), p(3) * ap(3), p(4) * ap(4)]);
hold(ai, 'on');
src = findobj(ax, 'Type', 'line', '-not', 'Tag', 'gain', '-not', 'Tag', 'vline');
copyobj(flipud(src), ai);
set(ai, 'XScale', get(ax, 'XScale'), 'YScale', get(ax, 'YScale'), 'XLim', xl, 'YLim', yl, ...
    'FontName', G.FN, 'FontSize', G.AFS - 1.5, 'Box', 'on', 'LineWidth', 0.5, ...
    'TickDir', 'in', 'Layer', 'top', 'Color', 'w');
grid(ai, 'on'); try; set(ai, 'GridAlpha', 0.15); catch; end
if isfield(I, 'xticks'); set(ai, 'XTick', I.xticks(:)'); end
if isfield(I, 'yticks'); set(ai, 'YTick', I.yticks(:)'); end
if ~getf(I, 'ticks', true); set(ai, 'XTickLabel', [], 'YTickLabel', []); end
end

function s = find_series(reg, key)
for i = 1:numel(reg)
    if strcmp(reg(i).id, key) || strcmp(reg(i).label, key); s = reg(i); return; end
end
error('no series with id/label "%s"', key);
end

function x = cross_x(s, yt, xs, ys)
% first x where the curve crosses level yt (interpolated in plot space)
X = s.x; Y = s.y; if strcmp(ys, 'log'); Y = log10(Y); yt = log10(yt); end
if strcmp(xs, 'log'); X = log10(X); end
k = find((Y(1:end-1) - yt) .* (Y(2:end) - yt) <= 0, 1);
if isempty(k); error('curve "%s" never reaches the target level', s.label); end
x = X(k) + (yt - Y(k)) * (X(k+1) - X(k)) / (Y(k+1) - Y(k));
if strcmp(xs, 'log'); x = 10^x; end
end

function y = interp_y(s, xt, xs, ys)
X = s.x; Y = s.y;
if strcmp(xs, 'log'); X = log10(X); xt = log10(xt); end
if strcmp(ys, 'log'); Y = log10(Y); end
y = interp1(X, Y, xt, 'linear');
if isnan(y); error('x = %g outside the range of "%s"', xt, s.label); end
if strcmp(ys, 'log'); y = 10^y; end
end

function u = to_n(ax, v, a)
A = upper(a); u = nrm(v, get(ax, [A 'Lim']), get(ax, [A 'Scale']), get(ax, [A 'Dir']));
end

function v = from_n(ax, u, a)
A = upper(a); lim = get(ax, [A 'Lim']);
if strcmp(get(ax, [A 'Dir']), 'reverse'); u = 1 - u; end
if strcmp(get(ax, [A 'Scale']), 'log')
    v = 10 .^ (log10(lim(1)) + u * (log10(lim(2)) - log10(lim(1))));
else
    v = lim(1) + u * (lim(2) - lim(1));
end
end

function u = nrm(v, lim, scl, dr)
if strcmp(scl, 'log'); v = log10(max(v, realmin)); lim = log10(lim); end
u = (v - lim(1)) / (lim(2) - lim(1));
if strcmp(dr, 'reverse'); u = 1 - u; end
end

function tick_format(ax, S)
% fixed decimals on tick labels, e.g. "ytickformat": "%.1f" gives 0.0 0.2 ... 1.0
ax_ = {'x', 'y'};
for k = 1:2
    f = [ax_{k} 'tickformat'];
    if ~isfield(S, f); continue; end
    T = upper(ax_{k});
    t = get(ax, [T 'Tick']); set(ax, [T 'Tick'], t);
    lab = cell(1, numel(t));
    for q = 1:numel(t); lab{q} = sprintf(S.(f), t(q)); end
    set(ax, [T 'TickLabel'], lab);
end
end

function stretch_vlines(ax)
% vertical guides always span the final y range (after any legend headroom)
v = findobj(ax, 'Tag', 'vline');
for i = 1:numel(v); set(v(i), 'YData', ylim(ax)); end
end

function set_scales(ax, S)
if strcmp(getf(S, 'xscale', 'linear'), 'log'); set(ax, 'XScale', 'log'); end
if strcmp(getf(S, 'yscale', 'linear'), 'log'); set(ax, 'YScale', 'log'); end
if isfield(S, 'xlim'); xlim(ax, S.xlim(:)'); end
if isfield(S, 'ylim'); ylim(ax, S.ylim(:)'); end
if isfield(S, 'xticks'); set(ax, 'XTick', S.xticks(:)'); end
if isfield(S, 'xticklabels'); set(ax, 'XTickLabel', S.xticklabels); end
if isfield(S, 'yticks'); set(ax, 'YTick', S.yticks(:)'); end
if isfield(S, 'yticklabels'); set(ax, 'YTickLabel', S.yticklabels); end
if strcmp(getf(S, 'xdir', 'normal'), 'reverse'); set(ax, 'XDir', 'reverse'); end
set(ax, 'XMinorTick', 'off', 'YMinorTick', 'off');
try; set(ax, 'XMinorGrid', 'off', 'YMinorGrid', 'off'); catch; end
end

function FN = pick_font(isOct)
FN = 'Arial';
if isOct; return; end
try
    f = listfonts;
    if ~any(strcmpi(f, 'Arial')); FN = 'Helvetica'; end
catch
end
end

function v = getf(s, f, d)
if isfield(s, f) && ~isempty(s.(f)); v = s.(f); else; v = d; end
end
