function [sFeat,Sf,Nf,curve,ErrorCurve] = HSMAOA(feat,label,N,max_FEs,HO)

% HSMAOA Feature Selection Code
% Based on: "HSMAOA: An enhanced arithmetic optimization algorithm with an adaptive hierarchical structure..." [cite: 1]
%
% Inputs:
%   feat      - feature matrix (samples x dims)
%   label     - class labels
%   N         - population size
%   max_FEs   - maximum number of fitness evaluations
%   HO        - Splitting Percentage (Validation and Training)
%
% Outputs:
%   sFeat      - selected features
%   Sf         - indices of selected features
%   Nf         - number of selected features
%   curve      - best fitness value at each evaluation
%   ErrorCurve - corresponding error at each evaluation

%% Problem Definition

fun = @jFitnessFunction; % Ensure this function is in your path

Dim = size(feat,2);
nVar = Dim;
nPop = N;
lb = 0; 
ub = 1; 
VarMin = lb;
VarMax = ub;
thres = 0.5;

VarSize = [1 nVar]; 

% HSMAOA Specific Parameters [cite: 23]
Mu = 0.499;
Alpha = 5;
Min = 0.2;
Max = 1.0;
b_spiral = 2;       % Spiral control parameter [cite: 23]
lambda_mut = 0.5;   % Mutation factor 

% Counters and Max Iterations
fes = 0;            % Fitness evaluation counter
Max_Iter = round(max_FEs / nPop); % Estimate Max Iterations for time-varying parameters
t = 0;              % Current Iteration counter
curve = zeros(1, max_FEs);
ErrorCurve = zeros(1, max_FEs);

%% Initialization

empty_individual.Position = [];
empty_individual.Cost     = [];
empty_individual.Error    = [];
empty_individual.BestPos  = [];
empty_individual.BestCost = [];

pop = repmat(empty_individual, nPop, 1);
BestSol.Cost = inf;

% Initialize Population [cite: 17]
for i=1:nPop
    pop(i).Position = unifrnd(VarMin, VarMax, VarSize);
    [pop(i).Cost, pop(i).Error] = fun(feat, label, pop(i).Position, HO, thres);
    fes = fes + 1;
    
    if pop(i).Cost < BestSol.Cost
        BestSol = pop(i);
        BestSol.BestPos = pop(i).Position;
        BestSol.BestCost = pop(i).Cost;
    end
    
    % Track history
    curve(fes) = BestSol.Cost;
    ErrorCurve(fes) = BestSol.Error;
end

%% Main Loop
while fes < max_FEs
    t = t + 1; % Increment iteration counter
    
    % 1. Update Time-varying Parameters MOA and MOP [cite: 17, 18]
    MOA = Min + t * ((Max - Min) / Max_Iter);
    MOP = 1 - ((t)^(1/Alpha) / (Max_Iter)^(1/Alpha));
    
    % 2. Sort Population (Required for Hierarchy and Ranked Mutation) [cite: 21, 30]
    [~, SortOrder] = sort([pop.Cost]);
    pop = pop(SortOrder);
    
    % Update Global Best after sort
    if pop(1).Cost < BestSol.Cost
        BestSol = pop(1);
    end
    
    % 3. Calculate Branching Degree 'm' for Adaptive Hierarchy [cite: 21]
    % Eq. (10): m decreases as iterations proceed
    m = floor(nPop * (1 - t/Max_Iter));
    if m < 2, m = 2; end
    
    % Determine number of Leaders (Layer 1 + Layer 2)
    num_leaders = 1 + m;
    
    % Create new population holder
    new_pop_pos = zeros(nPop, nVar);
    
    % --- Position Update Phase ---
    for i = 1:nPop
        r1 = rand();
        
        if r1 > MOA
            % === Exploration: Spiral-Guided Random Walk Mechanism  ===
            % Eq. (8): Theta calculation
            theta = 1 / exp(sign(rand()-0.5) * tan((pi/2) * (t/Max_Iter)));
            
            % Eq. (9): Step size factor w
            w = randn() * cos(theta);
            
            % Select random individual for spiral center
            idx_alpha = randi(nPop);
            X_alpha = pop(idx_alpha).Position;
            
            r2 = rand();
            if r2 > 0.5
                % Eq. (7) Branch 1 (Guided Division variant)
                sign_val = sign(rand() - 0.5);
                new_pop_pos(i, :) = X_alpha + sign_val .* cos(2 * theta) .* (w .* X_alpha + b_spiral * theta);
            else
                % Eq. (7) Branch 2 (Guided Multiplication variant)
                sign_val = sign(rand() - 0.5);
                new_pop_pos(i, :) = X_alpha + sign_val .* sin(2 * theta) .* (w .* X_alpha + b_spiral * theta);
            end
            
        else
            % === Exploitation: Adaptive Hierarchy Leader/Follower  ===
            
            if i <= num_leaders
                % -- LEADER UPDATE (Eq. 5) -- [cite: 19]
                % Leaders use standard AOA exploitation
                r3 = rand();
                if r3 > 0.5
                    new_pop_pos(i, :) = BestSol.Position - MOP .* ((VarMax - VarMin) * Mu + VarMin);
                else
                    new_pop_pos(i, :) = BestSol.Position + MOP .* ((VarMax - VarMin) * Mu + VarMin);
                end
            else
                % -- FOLLOWER UPDATE (Eq. 11) -- [cite: 29]
                
                % Identify Parent 'k' using Eq. (12) [cite: 29]
                % Using (i-1) to adjust for Matlab's 1-based indexing logic relative to the tree structure
                k = floor((i - 2) / m) + 1; 
                if k < 1, k = 1; end
                
                % Select a Random Leader
                L_idx = randi(num_leaders);
                
                X_parent = pop(k).Position;
                X_leader = pop(L_idx).Position;
                X_current = pop(i).Position;
                
                % Eq. (11): Average of Parent, Leader, and Self [cite: 29]
                new_pop_pos(i, :) = (X_parent + X_leader + X_current) / 3;
            end
        end
    end
    
    % Boundary Check and Evaluation for Position Update
    for i = 1:nPop
        % Boundary Control
        new_pop_pos(i, :) = max(new_pop_pos(i, :), VarMin);
        new_pop_pos(i, :) = min(new_pop_pos(i, :), VarMax);
        
        % Evaluate
        if fes < max_FEs
            [cost, error] = fun(feat, label, new_pop_pos(i, :), HO, thres);
            fes = fes + 1;
            
            % Greedy Selection (Standard) [cite: 20]
            if cost < pop(i).Cost
                pop(i).Position = new_pop_pos(i, :);
                pop(i).Cost = cost;
                pop(i).Error = error;
            end
            
            % Update Global Best
            if pop(i).Cost < BestSol.Cost
                BestSol = pop(i);
            end
            
            curve(fes) = BestSol.Cost;
            ErrorCurve(fes) = BestSol.Error;
        end
    end
    
    % === Differential Mutation Strategy Based on Ranked Selection  ===
    % (Algorithm 1 in paper)
    
    % Population is already sorted from step 2 (updated greedily above)
    % We create a temporary population for mutation
    pop_mut = pop; 
    
    for i = 1:nPop
        if fes >= max_FEs, break; end
        
        % Select 3 distinct individuals (r1, r2, r3) based on rank 
        % Eq (13): p_i = s_i / N. 
        % Selection logic: "While p_r > rand... Reselect". 
        % High rank index (worse fitness) -> High p -> High chance to loop/reselect.
        % Low rank index (better fitness) -> Low p -> Low chance to loop -> Selected.
        
        r_indices = zeros(1, 3);
        count = 0;
        
        while count < 3
            cand = randi(nPop);
            rank_prob = cand / nPop; % Eq. (13) 
            
            % Check selection condition (Algorithm 1, line 4) [cite: 31]
            if (rank_prob <= rand()) && (cand ~= i) && (~ismember(cand, r_indices))
                count = count + 1;
                r_indices(count) = cand;
            end
            % Safety break for very small populations or edge cases
            if rand() < 0.05 && count < 3 
                 cand = randi(nPop);
                 if cand ~= i && ~ismember(cand, r_indices)
                     count = count + 1;
                     r_indices(count) = cand;
                 end
            end
        end
        
        idx1 = r_indices(1);
        idx2 = r_indices(2);
        idx3 = r_indices(3);
        
        % Perform Mutation Eq. (14) 
        % V = X + lambda*(Xr1 - Xr2) + (1-lambda)*(Xbest - Xr3)
        V = pop(i).Position + lambda_mut * (pop(idx1).Position - pop(idx2).Position) ...
            + (1 - lambda_mut) * (BestSol.Position - pop(idx3).Position);
        
        % Boundary Check
        V = max(V, VarMin);
        V = min(V, VarMax);
        
        % Evaluate Mutant
        [cost_mut, error_mut] = fun(feat, label, V, HO, thres);
        fes = fes + 1;
        
        % Greedy Selection for Mutation Eq. (15) 
        if cost_mut < pop(i).Cost
            pop(i).Position = V;
            pop(i).Cost = cost_mut;
            pop(i).Error = error_mut;
        end
        
        % Update Global Best
        if pop(i).Cost < BestSol.Cost
            BestSol = pop(i);
        end
        
        curve(fes) = BestSol.Cost;
        ErrorCurve(fes) = BestSol.Error;
    end
    
end

% Handle remaining curve if fes exceeds max_FEs slightly or loop ends
if fes < max_FEs
    curve(fes+1:end) = BestSol.Cost;
    ErrorCurve(fes+1:end) = BestSol.Error;
end
curve = curve(1:max_FEs);
ErrorCurve = ErrorCurve(1:max_FEs);

%% Output Feature Selection Results
Select_Index = find(BestSol.Position > thres);
Sf    = Select_Index;
Nf    = length(Sf);
sFeat = feat(:,Sf);

end