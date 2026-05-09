function [sFeat,Sf,Nf,Curve,ErrorCurve] = jSFOA(feat,label,Npop,Max_fes,HO)
% SFOA as a wrapper for feature selection using jFitnessFunction
% Same movement and acceptance logic as the original array-based SFOA

% ---- Problem setup
fun   = @jFitnessFunction;
thres = 0.5;

[nSamp, nD] = size(feat);
lb = 0; ub = 1;                      % continuous search space in [0,1]
lbv = lb*ones(1,nD); ubv = ub*ones(1,nD);

% ---- Algo params
GP = 0.5;

% ---- State
Curve      = zeros(1,Max_fes);
ErrorCurve = zeros(1,Max_fes);

Xpos   = rand(Npop,nD).*(ubv-lbv) + lbv;
newX   = zeros(Npop,nD);
Fitness    = inf(1,Npop);
FitErr     = inf(1,Npop);

% ---- Initial evaluation
for i = 1:Npop
    [Fitness(i), FitErr(i)] = fun(feat, label, Xpos(i,:), HO, thres);
end
[fvalbest, idxBest] = min(Fitness);
xposbest = Xpos(idxBest,:);
errbest  = FitErr(idxBest);

% ---- Main loop
fes = 1;
while fes <= Max_fes
    theta = (pi/2) * (fes/Max_fes);
    ct    = cos(theta);
    st    = sin(theta);
    tEO   = ((Max_fes - fes)/Max_fes) * ct;
    regen = exp(-fes*Npop/Max_fes);

    if rand < GP
        % -------- Exploration
        for i = 1:Npop
            % start from current position
            row = Xpos(i,:);

            if nD > 5
                jp1 = randperm(nD,5);
                for j = 1:5
                    idx = jp1(j);
                    pm  = (2*rand - 1) * pi;
                    if rand < GP
                        row(idx) = row(idx) + pm*(xposbest(idx) - row(idx)) * ct;
                    else
                        row(idx) = row(idx) - pm*(xposbest(idx) - row(idx)) * st;
                    end
                    if row(idx) > ubv(idx) || row(idx) < lbv(idx)
                        row(idx) = Xpos(i,idx);
                    end
                end
            else
                % nD <= 5
                jp2 = ceil(nD*rand);             % preserve RNG pattern
                im  = randperm(Npop);
                if Npop == 1, im(2) = 1; end
                rand1 = 2*rand - 1;
                rand2 = 2*rand - 1;

                v = tEO*Xpos(i,jp2) ...
                    + rand1*(Xpos(im(1),jp2) - Xpos(i,jp2)) ...
                    + rand2*(Xpos(im(2),jp2) - Xpos(i,jp2));
                if v > ubv(jp2) || v < lbv(jp2), v = Xpos(i,jp2); end
                row(jp2) = v;
            end

            % clamp
            row = min(max(row, lbv), ubv);
            newX(i,:) = row;
        end
    else
        % -------- Exploitation
        k  = min(5, Npop);
        df = randperm(Npop, k);
        dm = xposbest - vertcat(Xpos(df,:));   % k x nD

        for i = 1:Npop
            r1 = rand; r2 = rand;
            if k >= 2
                kp = randperm(k,2);
                row = Xpos(i,:) + r1*dm(kp(1),:) + r2*dm(kp(2),:);
            else
                row = Xpos(i,:) + r1*dm(1,:);
            end
            if i == Npop
                row = regen .* Xpos(i,:);
            end
            newX(i,:) = min(max(row, lbv), ubv);
        end
    end

    % -------- Fitness evaluation and accept
    for i = 1:Npop
        [newFit, newErr] = fun(feat, label, newX(i,:), HO, thres);
        fes = fes + 1;
        if newFit < Fitness(i)
            Fitness(i) = newFit;
            FitErr(i)  = newErr;
            Xpos(i,:)  = newX(i,:);
            if newFit < fvalbest
                fvalbest = newFit;
                xposbest = Xpos(i,:);
                errbest  = newErr;
            end
        end
        Curve(fes)      = fvalbest;
        ErrorCurve(fes) = errbest;
    end
    if fes>=Max_fes % If number of fitness evaluation exceed, break cycle
        break;
    end % End fes


end

% ---- Decode best to indices and features

Select_Index = find(xposbest > thres);
NotSelect_Index = find(xposbest <= thres);
xposbest(Select_Index) = 1;
Sf    = Select_Index;
Nf    = length(Sf);
sFeat = feat(:,Sf);
end
