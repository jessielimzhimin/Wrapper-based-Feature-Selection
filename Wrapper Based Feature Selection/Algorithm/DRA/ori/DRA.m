
%_____________________________________________________________________________________________%
%  source code:  Divine Religions Algorithm (DRA)                                             %
%                                                                                             %
%  Developed in: MATLAB                                                                       %
% --------------------------------------------------------------------------------------------%
%  Main paper:   Divine Religions Algorithm: a novel social-inspired meta-heuristic           %
%                algorithm for engineering and continuous optimization problems               %
%                DOI: https://doi.org/10.1007/s10586-024-04954-x                              %                                                                 
%  Emails:       nima.khodadadi@miami.edu                                                     %
%  Emails:       ali.mozhdehi@iau.ir                                                          %
%_____________________________________________________________________________________________%
% Note:
% Due to the stochastic nature of meta-heuristic algorithms, different runs
% may lead to slightly different results.
% -------------------------------------------------------------------------

function [BestCost,BestSol,cg_curve]=DRA(N,Max_Iteration,lb,ub,dim,func)
    %% Problem Definition %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    tic
    format shortG
    fobj=func;                                   % Cost Function
    NumberVariables=dim;                         % Number of Deciison Variables
    VariablesSize=[1 NumberVariables];           % Decision Variables Matrix Size
    VariablesMin=lb;                             % Decision Variables Lower Bound
    VariablesMax=ub;                             % Decision Variables Upper Bound
    
    %% Divine Religions Parameters %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    MaxIteration=Max_Iteration;                  % Maximum Number of Iterations
    BPsize=N;                                    % Belief Profile Size (Population Size)
    NumberGroup=5;                               % Number of Groups
    NumberFollower=BPsize-NumberGroup;           % Number of Followers
    BPSP=0.5;                                    % Belief Profile Consideration Rate
    MP=0.5;                                      % Miracle Rate
    PP=0.9;                                      % proselytism Consideration Rate
    RP=0.2;                                      % Reward or Penalty Consideration Rate
    tic;
    %% Initialization %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Empty Belief Profile Structure
    empty_Belief.Belief=[];
    empty_Belief.Cost=[];
    
    %% Initialize Belief Profile
    BP=repmat(empty_Belief,BPsize,1);
    X=repmat(empty_Belief,1,1);
    Leader=repmat(empty_Belief,1,1);
    BestCost=zeros(MaxIteration,1);
    
    % Create Initial Followers
    for i=1:BPsize
        BP(i).Belief=unifrnd(VariablesMin,VariablesMax,VariablesSize);
        BP(i).Cost=fobj(BP(i).Belief);
    end
    
    %% Initialize Groups and Assign Missionarys & Followers %%%%%%%%%%%%%%%
    missionary=BP(1:NumberGroup);
    Follower=BP(NumberGroup+1:end);
    
    empty_Group.missionary=[];
    empty_Group.Follower=[];
    empty_Group.NumberFollower=0;
    empty_Group.TotalCost=[];
    
    Group=repmat(empty_Group,NumberGroup,1);
    
    % Assign Missionaries to Groups
    for k=1:NumberGroup
        Group(k).missionary=missionary(k);
    end
    
    % Assign Followers to Groups
    for j=1:NumberFollower
        k=randi([1 NumberGroup]);
        Group(k).Follower=[Group(k).Follower
                Follower(j)];
        Group(k).NumberFollower=Group(k).NumberFollower+1;
    end
    %% DRA Main Loop %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
     for it=1:MaxIteration
        MP=(1*rand)*(1-(it/MaxIteration*2))*(1*rand());  %1-0
        
        [~, MinOrder]=min([BP.Cost]);           % Define a perfect Follower(Leader)
        Leader=BP(MinOrder);
        
        NewFollower=repmat(empty_Belief,1,1);   % Absorption an Follower and  Initialize Array for New Follower
        NewFollower.Belief=unifrnd(VariablesMin,VariablesMax,VariablesSize);
    
        if rand<=BPSP                           % Select Operator and Use Belief Profile
            X.Belief = Leader.Belief * (rand-cos(rand)); 
        end 
    
        for i=1:BPsize  
             % Exploration:
             if rand<=MP                             % Miracle Operator to Followers
                if rand<=0.5 
                    X.Belief=  BP(i).Belief*cos(pi/2)*(rand-cos(rand));
                else
                    X.Belief = BP(i).Belief+rand*(BP(i).Belief-round(1^rand)* BP(i).Belief);
                end
            % Exploitation:
            else                           % proselytism Operator and Use Leader Profile
                if rand<(1-MP)
                    X.Belief = BP(i).Belief * (1-MP) + (1-(mean([BP(i).Belief]))) - (rand-4*sin(sin(3.14*rand)));
                else
                    X.Belief = BP(i).Belief * (rand-2*rand-mean(BP(i).Belief))*(2*rand-(1-MP));
                end
            end
            X.Belief = max(X.Belief,VariablesMin);
            X.Belief = min(X.Belief,VariablesMax);
            NewFobj=fobj(X.Belief);
            if NewFobj <  BP(i).Cost
                BP(i).Cost=NewFobj;
                BP(i).Belief =X.Belief;
            end
        end
    %% Calculating Fitness New Follower %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        index=randi([1 BPsize]);
        NewFollower.Belief= BP(index).Belief * (rand-sin(rand));   
     
    %% Reward or penalty operator %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        index=randi([1 BPsize]);
        if rand>=RP
            X.Belief = BP(index).Belief + (1-randn());           % Reward Operator for Followers
        else
            X.Belief = BP(index).Belief - (1+randn());           % penalty Operator for Followers
        end  
    %% Replacement operator %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        index=randi([1 NumberGroup]);
        missionary=Group(index).missionary;
        Follower=Group(index).Follower;
    
        Group(index).missionary=Follower;
        Group(index).Follower=missionary;
    %% Update Belief Profile in other word Merge Belief Profile and New Follower
        BP(end).Belief =NewFollower.Belief;
   
    %% Define Results%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        % Store Best Cost Ever Found
        [BestCost, MinOrder]=min([BP.Cost]);
        BestSol=BP(MinOrder).Belief;
        cg_curve(it)=BP.Cost;
     end
end