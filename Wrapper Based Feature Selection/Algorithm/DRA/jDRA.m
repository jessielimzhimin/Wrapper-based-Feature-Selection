function [sFeat,Sf,Nf,curve,ErrorCurve]=jDRA(feat,label,N,max_FEs,HO)
%% Problem Definition %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
format shortG
fun=@jFitnessFunction;                                  % Cost Function
dim = size(feat,2);
NumberVariables=dim;                         % Number of Deciison Variables
VariablesSize=[1 NumberVariables];           % Decision Variables Matrix Size
VariablesMin=0;                             % Decision Variables Lower Bound
VariablesMax=1;                             % Decision Variables Upper Bound
thres = 0.5;
%% Divine Religions Parameters %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
BPsize=N;                                    % Belief Profile Size (Population Size)
NumberGroup=5;                               % Number of Groups
NumberFollower=BPsize-NumberGroup;           % Number of Followers
BPSP=0.5;                                    % Belief Profile Consideration Rate
MP=0.5;                                      % Miracle Rate
PP=0.9;                                      % proselytism Consideration Rate
RP=0.2;                                      % Reward or Penalty Consideration Rate
%% Initialization %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Empty Belief Profile Structure
empty_Belief.Belief=[]; %Position
empty_Belief.Cost=[];
empty_Belief.Error=[];
%% Initialize Belief Profile
BP=repmat(empty_Belief,BPsize,1);
X=repmat(empty_Belief,1,1);
Leader=repmat(empty_Belief,1,1);
BestCost=zeros(max_FEs,1);
fes = 0;
fes2=1;
curve      = zeros(1,max_FEs);
ErrorCurve = zeros(1,max_FEs);
% Create Initial Followers
for i=1:BPsize
    BP(i).Belief=unifrnd(VariablesMin,VariablesMax,VariablesSize);
    %BP(i).Cost=fun(BP(i).Belief);
    [BP(i).Cost, BP(i).Error] = fun(feat, label, BP(i).Belief, HO, thres);
    fes = fes +1;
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
while fes<=max_FEs
    if fes >= max_FEs
        break;
    end
    MP=(1*rand)*(1-(fes/max_FEs*2))*(1*rand());  %1-0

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
        %NewFobj=fun(X.Belief);
        [X.Cost, X.Error] = fun(feat, label, X.Belief, HO, thres);
        fes = fes+1;
        if X.Cost<  BP(i).Cost
            BP(i).Cost=X.Cost;
            BP(i).Belief =X.Belief;
            BP(i).Error = X.Error;
            if BP(i).Cost <Leader.Cost
                Leader=BP(i);

            end
        end

       

        curve(fes2:fes)= Leader.Cost;
        ErrorCurve(fes2:fes)=Leader.Error;
        fes2=fes+1;
        if fes>=max_FEs
            break;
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
   
end


Select_Index = find(Leader.Belief > thres);
NotSelect_Index = find(Leader.Belief <= thres);
Leader.Belief(Select_Index) = 1;
Leader.Belief(NotSelect_Index) = 0;
Sf    = Select_Index;
Nf    = length(Sf);
sFeat = feat(:,Sf);
end