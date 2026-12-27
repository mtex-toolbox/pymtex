% the operations of bench/calcgrains_ops.py in MATLAB
function bench_calcgrains_ops(out, ops, K)

maps = struct;
names = {'small','peridotite_2.1','peridotite_6.1','peridotite_16.1','forsterite','forsterite_5','cracks', ...
  'peridotite_15','peridotite_pocket10','peridotite_pocket10_crack15','peridotite_delaunay'};
args = {{'angle',10*degree,'minPixel',5}, {'alpha',2.1,'minPixel',5}, {'alpha',6.1,'minPixel',5}, ...
  {'alpha',16.1,'minPixel',5}, {}, {'minPixel',5}, {'angle',5*degree}, {'angle',15*degree,'minPixel',5}, ...
  {'angle',15*degree,'minPixel',5,'alphaPocket',10}, {'angle',15*degree,'minPixel',5,'alphaPocket',10,'alphaCrack',15}, ...
  {'angle',15*degree,'minPixel',5,'delaunay'}};
src = {'small','peridotite','peridotite','peridotite','forsterite','forsterite','T1_clean_cracks', ...
  'peridotite','peridotite','peridotite','peridotite'};
ops = cellstr(ops);
for k = 1:numel(names)
  if any(startsWith(ops, names{k})) && ~isfield(maps, fieldName(src{k})), maps.(fieldName(src{k})) = load(src{k}); end
end
if any(strcmp(ops, 'peridotite_kinds')) && ~isfield(maps, 'peridotite'), maps.peridotite = load('peridotite'); end
% the partitions: the grain of every pixel
pNames = {'emsphinx_close','emsphinx_close_0.8','emsphinx_full_close','martensite_close','emsphinx_full','martensite', ...
  'emsphinx_variational','emsphinx_variational_0.8','emsphinx_full_variational'};
pArgs = {{'angle',1.5*degree,'minPixel',10,'closeInnerBoundary',0.4}, {'angle',1.5*degree,'minPixel',10,'closeInnerBoundary',0.8}, ...
  {'angle',1.5*degree,'minPixel',10,'closeInnerBoundary',0.4}, {'angle',3*degree,'minPixel',2,'alpha',12,'closeInnerBoundary',0.4}, ...
  {'angle',1.5*degree,'minPixel',10}, {'angle',3*degree,'minPixel',2,'alpha',12}, ...
  {'variational',1.5*degree,'minPixel',10}, {'variational',1.5*degree,'minPixel',10,'share',0.8}, {'variational',1.5*degree,'minPixel',10}};
pSrc = {'emsphinx_region','emsphinx_region','EMSphinx','martensite','EMSphinx','martensite','emsphinx_region','emsphinx_region','EMSphinx'};
pAlgo = [repmat({'closing of inner boundaries'}, 1, 6), repmat({'variational grain reconstruction'}, 1, 3)];
for k = 1:numel(pNames)
  if any(strcmp(ops, pNames{k})) && ~isfield(maps, fieldName(pSrc{k})), maps.(fieldName(pSrc{k})) = load(pSrc{k}); end
end
allOps = [names, strcat(names, '_bisectors'), {'peridotite_kinds'}, pNames];
T = cell(numel(allOps), 3);
for k = 1:2*numel(names)
  i = mod(k-1, numel(names)) + 1;
  T(k,:) = {allOps{k}, @() calcGrains(maps.(fieldName(src{i})), args{i}{:}, 'straighten', k <= numel(names)), @rows};
end
% the kind of every pixel of peridotite at 15 degree
T(2*numel(names)+1,:) = {'peridotite_kinds', @() classifyNotIndexed(maps.peridotite, 'angle', 15*degree), @(k) kindRows(k, maps.peridotite)};
for k = 1:numel(pNames)
  if ~any(strcmp(ops, pNames{k})), continue; end
  e = maps.(fieldName(pSrc{k})); a = pArgs{k};
  T(2*numel(names)+1+k,:) = {pNames{k}, @() withMap(e, a), @pixelRows};
end
algos = [repmat({'boundary straightening'}, 1, numel(names)), repmat({'grain segmentation'}, 1, numel(names)), {'notIndexed kinds'}, pAlgo];
reps = 3*ones(1, numel(allOps)); reps(contains(allOps, 'full')) = 1;
T = T(~cellfun(@isempty, T(:,1)),:);
crosscheckRun(out, T, ops, containers.Map(allOps, algos), K, {}, containers.Map(allOps, num2cell(reps)));

end


function f = fieldName(name)
f = matlab.lang.makeValidName(name);
end


function ebsd = load(name)
if startsWith(name, 'T1_'), ebsd = loadT1(name);
elseif strcmp(name, 'emsphinx_region'), ebsd = mtexdata('EMSphinx', 'silent'); ebsd = ebsd(inpolygon(ebsd, [40 30 80 60]));
else, ebsd = mtexdata(name, 'silent'); end
end


% calcGrains with the map it returns
function out = withMap(ebsd, args)
[grains, ebsd] = calcGrains(ebsd, args{:});
out = {grains, ebsd};
end


% the grain count, then the grain id of every pixel at its position
function R = pixelRows(out)
g = out{1}; e = out{2};
R = [length(g) nnz(g.isIndexed) 0 0; e.x(:) e.y(:) double(e.grainId(:)) zeros(length(e), 1)];
end


% the grain count, then the segments of both boundaries between two grains
function R = rows(g)
R = [length(g) nnz(g.isIndexed) 0 0];
for gB = {g.boundary, g.innerBoundary}
  V = [gB{1}.allV.x(:) gB{1}.allV.y(:)];
  ok = all(gB{1}.grainId > 0, 2);
  R = [R; V(gB{1}.F(ok,1),:) V(gB{1}.F(ok,2),:)]; %#ok<AGROW>
end
end


% the position of every pixel and the code of its kind, 1 pore to 6 indexed
function R = kindRows(kinds, ebsd)
R = [ebsd.x(:) ebsd.y(:) double(kinds(:)) zeros(numel(kinds), 1)];
end


% an instance of the grain benchmark on its grid, as bench_grains.m reads it
function ebsd = loadT1(name)
d = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'out', 'grains', 'T1');
fid = fopen(fullfile(d, [name '.bin']), 'r'); A = fread(fid, [7 inf], 'double', 0, 'ieee-le'); fclose(fid);
lines = splitlines(strtrim(fileread(fullfile(d, [name '.phases']))));
CSList = {'notIndexed'};
for k = 1:numel(lines)
  f = strsplit(lines{k}, sprintf('\t'), 'CollapseDelimiters', false);
  al = {};
  if numel(f) > 4 && ~isempty(f{5}), al = strsplit(f{5}, ','); end
  CSList{end+1} = crystalSymmetry(f{2}, str2num(f{3}), str2num(f{4})*degree, al{:}, 'mineral', f{1}); %#ok<ST2NM,AGROW>
end
pos = vector3d(A(1,:).', A(2,:).', zeros(size(A,2),1));
rot = rotation(quaternion(A(4,:).', A(5,:).', A(6,:).', A(7,:).'));
ebsd = EBSD(pos, rot, A(3,:).' + 1, CSList, struct(), 'phaseMap', 0:numel(CSList)-1);
ebsd = ebsd.gridify;
end
