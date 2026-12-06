% the operations of bench/energy_ops.py in MATLAB, on a branch that has calcParentFromEnergy
function bench_energy_ops(out, ops, K)

names = {'energy_families','energy_pixel','energy_retained','energy_noretained'};
maps = {'martensite','martensite','emsland','emsland'};
opts = {{}, {'pixel'}, {'pixel'}, {'pixel','retained',false}};
prepared = struct;
for k = 1:numel(names)
  if any(strcmp(ops, names{k})) && ~isfield(prepared, maps{k}), prepared.(maps{k}) = prepare(maps{k}); end
end

T = [names.', cellfun(@(n) @() energy(n), names, 'UniformOutput', false).', ...
  cellfun(@(n) @(job) rows(n, job), names, 'UniformOutput', false).'];
crosscheckRun(out, T, ops, containers.Map(names, repmat({'energy parent reconstruction'}, 1, 4)), K, {}, ...
  containers.Map(names, {1, 1, 1, 1}));

  % a fresh job on the prepared map, since the reconstruction changes the job it runs on
  function job = energy(name)
    k = find(strcmp(names, name)); p = prepared.(maps{k});
    job = parentGrainReconstructor(p.ebsd, p.grains);
    job.p2c = p.p2c;
    job.calcParentFromEnergy('twin', CSL(3, job.csParent), 'silent', opts{k}{:});
  end

  function R = rows(name, job)
    if ~strcmp(name, 'energy_families')
      fm = job.familyModel; on = fm.pixelFamily(:) > 0; e = job.ebsdPrior;
      R = [e.pos.x(on) e.pos.y(on) fm.pixelFamily(on) fm.pixelTwinId(on)];
    else
      g = job.grains; c = g.centroid; q = g.meanRotation;
      R = [c.x c.y job.familyId g.twinId q.a q.b q.c q.d];
    end
  end

end

% the job of a crop as bench/energy_ops.py prepares it
function p = prepare(name)
ebsd = mtexdata(name, 'silent');
if strcmp(name, 'martensite'), ebsd = ebsd(1:120, 1:160); else, ebsd = ebsd(151:300, 201:400); end
[p.grains, p.ebsd] = calcGrains(ebsd, 'angle', 2*degree, 'minPixel', 2, 'alpha', 12, 'straighten', false);
job = parentGrainReconstructor(p.ebsd, p.grains);
job.p2c = orientation.KurdjumovSachs(job.csParent, job.csChild);
job.calcParent2Child;
p.p2c = job.p2c;
end
