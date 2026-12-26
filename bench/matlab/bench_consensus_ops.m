% the operations of bench/consensus_ops.py in MATLAB, on a branch that has calcParentFromConsensus
function bench_consensus_ops(out, ops, K)

names = {'consensus_field','consensus_twin','consensus_variant'};
ebsd = mtexdata('martensite', 'silent');
[grains, ebsd] = calcGrains(ebsd(1:120, 1:160), 'angle', 2*degree, 'minPixel', 2, 'alpha', 12, 'straighten', false);
job = parentGrainReconstructor(ebsd, grains);
p2c = orientation.KurdjumovSachs(job.csParent, job.csChild);
opts = {{}, {'twin', CSL(3, job.csParent)}, {'variant'}};

T = [names.', cellfun(@(n) @() consensus(n), names, 'UniformOutput', false).', repmat({@rows}, 3, 1)];
crosscheckRun(out, T, ops, containers.Map(names, repmat({'consensus parent reconstruction'}, 1, 3)), K, {}, ...
  containers.Map(names, {3, 3, 3}));

  % a fresh job, since the reconstruction changes the job it runs on
  function job = consensus(name)
    job = parentGrainReconstructor(ebsd, grains);
    job.p2c = p2c;
    job.calcParentFromConsensus(opts{strcmp(names, name)}{:});
  end

end

% a row per prior child grain: centroid, parent orientation, agreement
function R = rows(job)
c = job.grainsPrior.phaseId == job.childPhaseId; ct = job.grainsPrior(c).centroid;
q = job.grains.prop.meanRotation(c);
R = [ct.x ct.y q.a q.b q.c q.d job.grains.prop.agreement(c)];
end
