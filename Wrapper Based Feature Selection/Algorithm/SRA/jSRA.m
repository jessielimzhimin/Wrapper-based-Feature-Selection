function [sFeat, Sf, Nf, curve, ErrorCurve] = jSRA(feat, label, N, max_FEs, HO)
% SRA: Schrödinger Optimizer for Feature Selection
% Based on Hussein et al. (2025) - "Schrödinger optimizer: A quantum duality-driven metaheuristic..."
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
fun = @jFitnessFunction; % Ensure jFitnessFunction.m is in the path

Dim = size(feat, 2);
lb = 0;
ub = 1;
thres = 0.5;

% SRA Parameters
k_scaling = 1;      % Scaling factor k (Eq. 23), set to 1 per Table 3
prob_reset = 0.03;  % Probability of random update (Eq. 25)

% Max Iterations calculation (since loop is based on FEs)
Max_Iter = round(max_FEs / N);

%% Initialization
empty_individual.Position = [];
empty_individual.Cost     = [];
empty_individual.Error    = [];

pop = repmat(empty_individual, N, 1);
BestSol.Cost = inf;
BestSol.Position = [];

% Initialize Population
for i = 1:N
    pop(i).Position = unifrnd(lb, ub, [1, Dim]);
    [pop(i).Cost, pop(i).Error] = fun(feat, label, pop(i).Position, HO, thres);
    
    if pop(i).Cost < BestSol.Cost
        BestSol = pop(i);
    end
end

% History for Newton's Law update (Eq. 23 requires previous position)
% Initially, previous position is same as current
pop_prev = pop;

curve = zeros(1, max_FEs);
ErrorCurve = zeros(1, max_FEs);
fes = N;

% Initial Curve Log
curve(1:fes) = BestSol.Cost;
ErrorCurve(1:fes) = BestSol.Error;

%% Main Loop
t = 1; % Iteration counter

while fes < max_FEs
    
    % 1. Sort Population by Fitness (Best to Worst)
    [~, SortOrder] = sort([pop.Cost]);
    pop = pop(SortOrder);
    % Synchronize pop_prev with sorted order to keep history aligned
    pop_prev = pop_prev(SortOrder);
    
    % Identify Best and Worst (after sorting, 1 is best, end is worst)
    X_best = pop(1).Position;
    X_worst = pop(end).Position;
    
    % Update Global Best
    if pop(1).Cost < BestSol.Cost
        BestSol = pop(1);
    end
    
    % 2. Calculate Wave Functions (Eq. 19)
    % Psi(x) = sin(x)
    Psi_best = sin(X_best);
    Psi_worst = sin(X_worst);
    
    % 3. Update Time-Varying Parameters
    % zc decreases linearly from 1 to 0 (Used in Eq. 20/21)
    zc = 1 - (t / Max_Iter);
    
    % TF(t) Threshold Function (Eq. 26)
    TF = (t / Max_Iter)^3;
    
    % Prepare next generation
    new_pop_pos = zeros(N, Dim);
    
    for i = 1:N
        % Current Agent State
        X_curr = pop(i).Position;
        X_prev = pop_prev(i).Position;
        Psi_curr = sin(X_curr);
        
        % Calculate p[i] (Eq. 22) - Probability switching threshold
        % Note: i is 1-based index in sorted population (1=Best)
        % Eq 22: p[i] = ((N-i)/N)^2. 
        % Paper indices usually 0 to N-1, here 1 to N. Adjusting:
        % Use i-1 to match paper's likely 0-based logic for p[i]
        rank_idx = i - 1; 
        p_i = ((N - rank_idx) / N)^2;
        
        % --- Random Update (Eq. 25) ---
        if rand() < prob_reset
            % Exploration: Random Re-initialization
            % Using Uniform distribution as standard for "random position"
            new_pop_pos(i, :) = lb + rand(1, Dim) * (ub - lb);
            
        else
            % --- Guided Exploration and Exploitation ---
            
            % Check Wave-Particle Switch
            if p_i >= TF
                % === Wave-Like Mode (Exploration) - Schrödinger Equation ===
                
                % Select random agents for interference
                idx_r1 = randi(N);
                idx_r2 = randi(N);
                Psi_r1 = sin(pop(idx_r1).Position);
                Psi_r2 = sin(pop(idx_r2).Position);
                
                % h parameter (Planck). In metaheuristics, physical constants 
                % are often stochastic or unit. Using rand() as a stochastic weight.
                h = rand(); 
                
                % Avoid division by zero in Psi_curr
                Psi_curr_safe = Psi_curr;
                Psi_curr_safe(abs(Psi_curr_safe) < 1e-10) = 1e-10;
                
                if rand() < 0.5
                    % Eq. 20
                    term1 = h * (Psi_best - Psi_worst);
                    term2 = p_i * (Psi_r1 - Psi_curr + Psi_r2);
                    delta = (term1 + term2) ./ Psi_curr_safe;
                    new_pop_pos(i, :) = X_best + rand() * zc * delta;
                else
                    % Eq. 21
                    term1 = h * (Psi_best - Psi_worst);
                    term2 = p_i * (Psi_r1 - Psi_curr + Psi_r2);
                    delta = (term1 + term2) ./ Psi_curr_safe;
                    new_pop_pos(i, :) = X_curr + rand() * zc * delta;
                end
                
            else
                % === Particle-Like Mode (Exploitation) - Newton's Laws ===
                
                if rand() < 0.5
                    % Eq. 23: Newton's Second Law (Finite Difference)
                    % x(t+1) = k*rand + 2*x(t) - x(t-1)
                    % k is scaling factor = 1
                    term_rand = k_scaling * rand(1, Dim);
                    new_pop_pos(i, :) = term_rand + 2 * X_curr - X_prev;
                else
                    % Eq. 24: Differential Exploitation
                    % x(t+1) = x_best - randu * (x_r1 - x_r2)
                    idx_r1 = randi(N);
                    idx_r2 = randi(N);
                    X_r1 = pop(idx_r1).Position;
                    X_r2 = pop(idx_r2).Position;
                    
                    % randu is standard normal distribution (randn)
                    randu = randn(1, Dim);
                    new_pop_pos(i, :) = X_best - randu .* (X_r1 - X_r2);
                end
            end
        end
        
        % Boundary Control
        new_pop_pos(i, :) = max(new_pop_pos(i, :), lb);
        new_pop_pos(i, :) = min(new_pop_pos(i, :), ub);
    end
    
    % Store current positions as 'previous' for next iteration (Newton's law)
    % Before we update pop with new better solutions, we save the current state
    % actually, Newton's law needs x(t) and x(t-1).
    % The loop above used 'pop' (x(t)) and 'pop_prev' (x(t-1)).
    % Now 'pop' becomes 'pop_prev' for the next generation.
    pop_prev = pop; 
    
    % Evaluation and Selection
    for i = 1:N
        if fes >= max_FEs, break; end
        
        [cost, error] = fun(feat, label, new_pop_pos(i, :), HO, thres);
        fes = fes + 1;
        
        % Greedy Selection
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
    
    t = t + 1;
end

% Fill remaining curve if early exit
if fes < max_FEs
    curve(fes+1:end) = BestSol.Cost;
    ErrorCurve(fes+1:end) = BestSol.Error;
end

%% Output Feature Selection Results
Select_Index = find(BestSol.Position > thres);
Sf    = Select_Index;
Nf    = length(Sf);
sFeat = feat(:, Sf);

end