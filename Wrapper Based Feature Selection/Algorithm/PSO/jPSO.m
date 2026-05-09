function [sFeat,Sf,Nf,curve,ErrorCurve] = jPSO(feat,label,N,max_FEs,HO)
    
% Define the fitness function of wrapper-based feature selection approach
% KNN classifier is used to evaluate the accuracy level
fun = @jFitnessFunction;

% To obtain total number of original feature
nVar = size(feat,2); 

% Parameters for Particle Swarm Optimization (PSO) Algorithm
lb = 0; %lower boundary
ub = 1; %upper boundary
thres = 0.5; % a threshold value used to convert the real-value into binary
F_max = 0.8; % upper boundary of scaling factor
F_min = 0.2; % lower boundary of scaling factor
nPop = N; % Population
VarMin=lb; % Lower Bound of Variables
VarMax=ub; % Upper Bound of Variables
FEmax=max_FEs;           % Maximum Fitness Evaluation Number (10000*nVar)
VarSize=[1 nVar];       % Size of Decision Variables Matrix
w=1;                    % Inertia Weight
wdamp=0.99;             % Inertia Weight Damping Ratio
c1=1.5;                 % Personal Learning Coefficient
c2=2.0;                 % Global Learning Coefficient
fes=0;                  % Fitness Evaluation number
fitG = inf;             % Best Fitness Result

% Velocity Limits
VelMax=0.1*(VarMax-VarMin);
VelMin=-VelMax;

% Initialization
empty_particle.Position=[];
empty_particle.Fit=[];
empty_particle.Error=[];
empty_particle.Velocity=[];
empty_particle.Best.Position=[];
empty_particle.Best.Fit=[];
empty_particle.Best.Error=[];

particle=repmat(empty_particle,nPop,1);
GlobalBest.Fit=inf;
fes = 0;
BestCost = 0;
tic

for i=1:nPop
    % Initialize Position
    particle(i).Position=unifrnd(VarMin,VarMax,VarSize);
    
    % Initialize Velocity
    particle(i).Velocity=zeros(VarSize);
    
    % Evaluation
    [particle(i).Fit, particle(i).Error] = fun(feat,label,particle(i).Position,HO, thres);
    %     particle(i).Cost = feval(fhd,particle(i).Position',benchmark_index);
    %     particle(i).Cost=CostFunction(particle(i).Position);
    
    % Update Personal Best
    particle(i).Best.Position=particle(i).Position;
    particle(i).Best.Fit=particle(i).Fit;
    particle(i).Best.Error=particle(i).Error;
    
    % Update Global Best
    if particle(i).Best.Fit<GlobalBest.Fit
        GlobalBest=particle(i).Best;
    end

%     % Update Personal Best
%     particle(i).Best.Position=particle(i).Position;
%     particle(i).Best.Cost=particle(i).Cost;
%     
%     % Update Global Best
%     if particle(i).Best.Cost<GlobalBest.Cost
%         GlobalBest=particle(i).Best;
%     end
    
end

%% PSO Main Loop
while fes <= FEmax % Define the maximum fitness value
    if fes>=FEmax % If number of fitness evaluation exceed, break cycle
        break;
    end
    
    for i=1:nPop % Define the each population
        if fes>=FEmax % If number of fitness evaluation exceed, break cycle
            break;
        end
        
        % Update Velocity
        particle(i).Velocity = w*particle(i).Velocity ...
            +c1*rand(VarSize).*(particle(i).Best.Position-particle(i).Position) ...
            +c2*rand(VarSize).*(GlobalBest.Position-particle(i).Position);
        
        % Apply Velocity Limits
        particle(i).Velocity = max(particle(i).Velocity,VelMin);
        particle(i).Velocity = min(particle(i).Velocity,VelMax);
        
        % Update Position
        particle(i).Position = particle(i).Position + particle(i).Velocity;
        
        % Velocity Mirror Effect
        IsOutside=(particle(i).Position<VarMin | particle(i).Position>VarMax);
        particle(i).Velocity(IsOutside)=-particle(i).Velocity(IsOutside);
        
        % Apply Position Limits
        particle(i).Position = max(particle(i).Position,VarMin);
        particle(i).Position = min(particle(i).Position,VarMax);
        
        % Evaluation
        [particle(i).Fit, particle(i).Error] = fun(feat,label,particle(i).Position,HO, thres);
%         particle(i).Cost = feval(fhd,(particle(i).Position)',benchmark_index);
        fes = fes + 1;
        
        % Update Personal Best
        if particle(i).Fit<particle(i).Best.Fit
            particle(i).Best.Position=particle(i).Position;
            particle(i).Best.Fit=particle(i).Fit;
            particle(i).Best.Error=particle(i).Error;
            
            % Update Global Best
            if particle(i).Best.Fit<GlobalBest.Fit
                GlobalBest=particle(i).Best;
            end
            
        else % Not improved
        end
        
%         % Update Personal Best
%         if particle(i).Cost<particle(i).Best.Cost
%             particle(i).Best.Position=particle(i).Position;
%             particle(i).Best.Cost=particle(i).Cost;
%             
%             % Update Global Best
%             if particle(i).Best.Cost<GlobalBest.Cost
%                 GlobalBest=particle(i).Best;
%             end
%             
%         else % Not improved
%         end
        
        curve(fes) = GlobalBest.Fit;
        ErrorCurve(fes) = GlobalBest.Error;
%         BestCost(fes)=GlobalBest.Cost-global_minimum_fitness;
%         disp(['Run = '  num2str(run) ...
%             ' , fes = ' num2str(fes) ...
%             ' | Best Cost = ' num2str(curve(fes))]);
        if fes>=FEmax % If number of fitness evaluation exceed, break cycle
            break;
        end % End fes (FEmax)
        
    end % End i (nPop)
    
    w=w*wdamp;
end % End fes (FEmax)

% Select features based on selected index
Select_Index = find(GlobalBest.Position > thres);
NotSelect_Index = find(GlobalBest.Position <= thres);
GlobalBest.Position(Select_Index) = 1;
GlobalBest.Position(NotSelect_Index) = 0;
Sf    = Select_Index;
Nf    = length(Sf);
sFeat = feat(:,Sf);

end