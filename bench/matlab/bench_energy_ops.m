% the operations of bench/energy_ops.py in MATLAB
function bench_energy_ops(out, ops, K)

names = {'energy_families','energy_pixel','energy_neighbour','energy_retained','energy_noretained','energy_localhost'};
maps = {'martensite','martensite','martensite','emsland','emsland','martensite'};
neighbour = [false false true false false false];
pixel = [false true true true true false];
opts = {{}, {}, {}, {}, {'retained',false}, {'localHost'}};
prepared = struct;
for k = 1:numel(names)
  if any(strcmp(ops, names{k})) && ~isfield(prepared, maps{k}), prepared.(maps{k}) = prepare(maps{k}); end
end

T = [names.', cellfun(@(n) @() energy(n), names, 'UniformOutput', false).', ...
  cellfun(@(n) @(job) rows(n, job), names, 'UniformOutput', false).'];
crosscheckRun(out, T, ops, containers.Map(names, repmat({'energy parent reconstruction'}, 1, 6)), K, {}, ...
  containers.Map(names, repmat({1}, 1, 6)));

  % a fresh job on the prepared map, since the reconstruction changes the job it runs on
  function job = energy(name)
    k = find(strcmp(names, name)); p = prepared.(maps{k});
    job = parentGrainReconstructor(p.ebsd, p.grains);
    job.p2c = p.p2c;
    if neighbour(k)
      job.calcParentFromNeighborEnergy('twin', CSL(3, job.csParent), opts{k}{:});
    else
      job.calcParentFromRegionEnergy('twin', CSL(3, job.csParent), 'silent', opts{k}{:});
    end
    if pixel(k), job.calcTwinPixels('alpha', 12); end
  end

  function R = rows(name, job)
    k = find(strcmp(names, name));
    if pixel(k)
      % the family and the twin of every measured pixel
      e = job.ebsdPrior; on = find(e.grainId(:) > 0 & ~isnan(e.rotations(:))); g = job.grains.id2ind(e.grainId(on));
      in = job.familyId(g) > 0; on = on(in); g = g(in); x = e.pos.x; y = e.pos.y;
      R = [x(on) y(on) job.familyId(g) job.grains.prop.twinId(g)];
    else
      g = job.grains; c = g.centroid; q = g.meanRotation;
      R = [c.x c.y job.familyId g.twinId q.a q.b q.c q.d];
    end
  end

end

% the job of a crop as bench/energy_ops.py prepares it
function p = prepare(name)
ebsd = mtexdata(name, 'silent');
if strcmp(name, 'martensite')
  ebsd = ebsd(1:120, 1:160); q = [-0.92353797100473156 0.044834357415474431 -0.06505956552351809 0.37527956171565807];
else
  ebsd = ebsd(151:300, 201:400); q = [-0.92550310109492917 -0.049409486728452238 0.047506715901595116 -0.37248600568228807];
end
[p.grains, p.ebsd] = calcGrains(ebsd, 'angle', 2*degree, 'minPixel', 2, 'alpha', 12, 'straighten', false);
job = parentGrainReconstructor(p.ebsd, p.grains);
p.p2c = orientation(quaternion(q(1), q(2), q(3), q(4)), job.csParent, job.csChild);
end
