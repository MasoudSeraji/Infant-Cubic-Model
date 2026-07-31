

%%
% plot -Log p-value * sign Diff
% Sample data for demonstration
T4=readtable('137TDScansFinal.xlsx');
demeancorAge=T4.Corrected_Age-mean(T4.Corrected_Age);
corAge=T4.Corrected_Age;
% x=demeancorAge;
% y1(:,1)=T4.AudCor;
% y1(:,2)=T4.AudIR;
% y1(:,3)=T4.AudVoxelInt;
% y1(:,4)=T4.AudNOV;
% y1(:,5)=T4.AudWADCOM;

net={'pMot','sMot','Att','Cer','Sub','pCog','pVis','Fro','sCog','sVis','DMN','Aud','Temp'};
%% Common design
num_networks = 13;
Final=zeros(num_networks);
x = demeancorAge(:);
X = [x.^3, x.^2, x, ones(size(x))];         % N x 4
[N,p] = size(X);
invXX = inv(X'*X);

num_networks = numel(net);
PCoef     = zeros(num_networks,4);
Sigma2    = zeros(num_networks,1);          % per-equation residual variance (df-corrected)
R         = zeros(N,num_networks);          % residuals matrix

% --- fit each network on the same X ---
for n = 1:num_networks
    y  = T4.([net{n} 'WADCOM']);
    % OLS (equivalent to polyfit for fixed design)
    beta = X \ y;                            % [a3;a2;a1;a0]
    yhat = X * beta;
    res  = y - yhat;

    PCoef(n,:) = beta.';                     % store coefficients
    Sigma2(n)  = sum(res.^2)/(N - p);        % df-corrected residual variance
    R(:,n)     = res;
    SSres = sum((y - yhat).^2);
    SStot = sum((y - mean(y)).^2);
    R2(n) = 1 - (SSres / SStot);
end

% Per-network coefficient variances (diagonal of Var(beta_i) = sigma_i^2 * (X'X)^{-1})
Variances = Sigma2 .* diag(invXX).';         % 1x4, same X so same scale; expand as needed
variances = repmat(Variances, num_networks, 1);

% Cross-equation residual covariance (SUR idea)
Sigma_e = (R' * R) / (N - p);                % 13x13

% Covariance across networks for the coefficient you compare:
k =3;                                       % NOTE: 1==x^3 term, 2==x^2, 3==x, 4==const
CovK = Sigma_e * invXX(k,k);                 % 13x13, Cov(beta_{·k})
%%
Delta = zeros(num_networks);
SE    = zeros(num_networks);
Tval    = zeros(num_networks);
P     = nan(num_networks);

for i = 1:num_networks
  for j = i+1:num_networks
    d = PCoef(i,k) - PCoef(j,k);
    var_diff = variances(i,k) + variances(j,k) - 2*CovK(i,j);
    se = sqrt(max(var_diff, eps));

    t  = d / se;                   % t-statistic
    df = N - p;                    % conservative df per equation
    pval = 2*(1 - tcdf(abs(t), df));
    Tval(i,j) = t;
    Delta(i,j)=d; SE(i,j)=se; P(i,j)=pval;
    Delta(j,i)=-d; SE(j,i)=se; P(j,i)=pval;
    Final(i,j)=-log10(pval) * sign(d);
  end
end


%%
alpha = 0.05;
n = num_networks;

% Checks
if ~exist('P','var') || ~ismatrix(P) || any(size(P) ~= [n n])
    error('P must be an n-by-n matrix of p-values (upper triangle filled).');
end
if ~exist('Final','var') || ~isequal(size(Final), [n n])
    error('Final must be an n-by-n matrix matching PPP.');
end

adj_p_rowwise = nan(n);      % BH q-values per row (asymmetric)
sig_rowwise   = false(n);    % significance mask per row

for i = 1:n
    idx = setdiff(1:n, i);          % the other networks for row i

    % collect the 12 p-values involving network i (from upper/lower as needed)
    p_row = nan(numel(idx),1);      % COLUMN
    for k = 1:numel(idx)
        j = idx(k);
       if i < j
          p_row(k) = P(i, j);
       else
          p_row(k) = P(j, i);
       end

    end

    % valid entries only
    valid = isfinite(p_row) & p_row>=0 & p_row<=1;
    q_row = nan(size(p_row));

    if any(valid)
        % BH-adjusted q-values via mafdr
        q_row(valid) = mafdr(p_row(valid), 'BHFDR', true);
    end

    % store back into row i at the corresponding columns
    adj_p_rowwise(i, idx) = q_row.';           % transpose to 1×12 for assignment
    sig_rowwise(i, idx)   = (q_row.' <= alpha);
end
%%

 lower_mask = tril(true(size(adj_p_rowwise)), -1);
 adj_p_rowwise(lower_mask) = NaN;

%% range correlation plot p_value
close all
network_names = {'Primary Motor', 'Secondary Motor', 'Attention', 'Cerebellum', 'Subcortical','vlPFC','Primary Visual','mPFC','dlPFC','Secondary Visual','DMN','Auditory','Temporal'};

data = Final; % Generate random data (10x10 matrix)
% lower_mask = tril(true(size(P)), -1);
% P(lower_mask) = NaN;
% Create a figure and plot the data using imagesc
figure(1);
imagesc(data);
colormap(parula); % Set colormap

% Customize the appearance
title('Difference of Cubic Parameter in NASS');
% xlabel('Iterations','FontWeight','bold');
% ylabel('States','FontWeight','bold');
colorbar; % Add colorbar
c = colorbar; % Save colorbar handle

% Set label for color bar
ylabel(c, '-Log_1_0(P-value) * Sign (Difference)', 'FontWeight', 'bold');

% Set line width
lineWidth = 3;

% Add grid lines
hold on;
for i = 0.5:1:size(data, 2) + 0.5
    plot([0.5, size(data, 2) + 0.5], [i, i], 'Color',[0.5,0.5,0.5], 'LineWidth', lineWidth);
    plot([i, i], [0.5, size(data, 1) + 0.5], 'Color',[0.5,0.5,0.5], 'LineWidth', lineWidth);
end
hold off;
% Specify the names of the networks on the x-axis and y-axis
xticks(1:length(network_names));
xticklabels(network_names);
yticks(1:length(network_names));
yticklabels(network_names);
xtickangle(90);
ax = gca;
ax.FontSize = 14;
colormap(bluewhitered)
% Iterate through the data matrix
for i = 1:size(data, 1)
    for j = 1:size(data, 2)
        % Check if the value is significant (you may need to adjust the condition)
        if (0 < adj_p_rowwise(i, j)) && (adj_p_rowwise(i, j)< 0.05) % Add your significance threshold here
            % Add a star to the text at the center of the box
            text(j, i, '*', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', 'FontSize', 22, 'FontWeight', 'bold', 'Color', 'yellow');
        end
    end
end
%%
% ----- Save corrected results to Excel -----
% save_path = '/Users/mseraji1/Library/CloudStorage/OneDrive-GeorgiaStateUniversity/UT Austin/Baby/conference paper/Fig3_infant2/FDR_corrected_Slope_NCM.xlsx';  % choose your output name
% 
% % Convert matrices to tables with network names as row/column labels
% p_table = array2table(adj_p_rowwise, 'VariableNames', network_names, 'RowNames', network_names);
% t_table = array2table(Tval, 'VariableNames', network_names, 'RowNames', network_names);
% 
% % Write both to different sheets
% writetable(p_table, save_path, 'Sheet', 'FDR_p_values', 'WriteRowNames', true);
% writetable(t_table, save_path, 'Sheet', 'T_or_Diff_values', 'WriteRowNames', true);
% 
% fprintf('✅ Saved FDR-corrected p-values and T/Diff values to %s\n', save_path);
% 
% minP=min(min(adj_p_rowwise))
% MaxT=max(max(Tval))


%%
% Pick a network index (e.g., 12 == 'Aud')
i = 8;                           % change as needed
y = T4.([net{i} 'WADCOM']);       % response
beta = PCoef(i,:).';              % [a3;a2;a1;a0] column
sigma2 = Sigma2(i);               % df-corrected residual variance for this network

% Smooth grid over observed x-range (x is demeaned age)
xg = linspace(min(x), max(x), 200).';
Xg = [xg.^3, xg.^2, xg, ones(size(xg))];
yg = Xg * beta;                   % fitted mean

% 95% pointwise confidence band for the mean fit
S  = Xg * invXX;                                  % helper
se = sqrt( sigma2 * sum(S .* Xg, 2) );            % sqrt(σ^2 * h invXX h')
ci = 1.96 * se;

figure; hold on;
scatter(x, y, 12, 'filled', 'MarkerFaceAlpha', 0.6);
plot(xg, yg, 'r-', 'LineWidth', 2);
plot(xg, yg+ci, 'k--', xg, yg-ci, 'k--');
grid on;
title(sprintf('%s — Cubic fit (with 95%% CI)', net{i}));
xlabel('Corrected Age (demeaned)');                % or use original age, see note below
ylabel([net{i} ' WADCOM']);
legend('Data','Fitted cubic','95% CI','Location','best');
xg_real = xg + mean(T4.Corrected_Age);
figure; hold on;
scatter(corAge, y, 12, 'filled', 'MarkerFaceAlpha', 0.6);
plot(xg_real, yg, 'r-', 'LineWidth', 2);
plot(xg_real, yg+ci, 'k--', xg_real, yg-ci, 'k--');
xlabel('Corrected Age');

%% FD and scanner check
%% ============================================================
%  Sensitivity checks for Motion (FD) and Scanner in your SUR framework
%  - Fits 3 models across 13 networks:
%     (1) Base cubic in age
%     (2) Base + FD regressor
%     (3) Base + Scanner regressor
%  - Compares age-related coefficients (cubic/quadratic/slope) stability
%  - Computes SUR-style cross-network coefficient covariance CovK for each model
%  - (Optional) tests FD/scanner term significance per network
%
%  IMPORTANT: Update the two lines below:
%     FD = T4.<your_FD_column>;
%     scanner = T4.<your_scanner_column>;
%  and set scanner coding for Prisma/Trio if needed.
%% ============================================================

clear; clc;

%% ---- Load data ----
T4 = readtable('137TDScansFinal.xlsx');

% Age (demeaned)
demeancorAge = T4.Corrected_Age - mean(T4.Corrected_Age, 'omitnan');
x = demeancorAge(:);
N = numel(x);

%% ---- Network list ----
net = {'pMot','sMot','Att','Cer','Sub','pCog','pVis','Fro','sCog','sVis','DMN','Aud','Temp'};
num_networks = numel(net);

%% ---- TODO: Set FD and Scanner variables ----
% ---- Motion summary (mean FD, one value per scan/subject) ----
% Change 'MeanFD' to the real column name in your table:
FD = T4.headMotion;   % <-- EDIT THIS LINE

% ---- Scanner label (Trio/Prisma or numeric) ----
% Change 'Scanner' to the real column name in your table:
scanner = T4.TR;  % <-- EDIT THIS LINE

% Convert scanner into 0/1 indicator (Prisma=1, Trio=0) if it's text/categorical.
% If scanner is already numeric 0/1, you can set scanner01 = scanner(:).
scanner01 = double(T4.TR == 0.800000011920929);   % Prisma=1, Trio=0
   % Prisma=1, else 0 (assumed Trio)
% If your labels differ, edit the string match above accordingly, e.g. "TIMTRIO" etc.

%% ---- Build design matrices ----
X_base = [x.^3, x.^2, x, ones(N,1)];                 % N x 4
X_FD   = [x.^3, x.^2, x, FD(:), ones(N,1)];          % N x 5
X_sc   = [x.^3, x.^2, x, scanner01(:), ones(N,1)];   % N x 5

%% ---- Fit all networks under each model ----
res_base = fit_all_networks(T4, net, X_base);
res_fd   = fit_all_networks(T4, net, X_FD);
res_sc   = fit_all_networks(T4, net, X_sc);

%% ---- Compare age-coefficient stability (Base vs +FD / +Scanner) ----
% Age terms are always columns 1:3 = [a3 a2 a1] for (x^3, x^2, x)
coefB = res_base.PCoef(:, 1:3);
coefF = res_fd.PCoef(:,   1:3);
coefS = res_sc.PCoef(:,   1:3);

coef_names = {'Cubic (x^3)','Quadratic (x^2)','Slope (x)'};

fprintf('\n===== Age-coefficient stability (Base vs +FD / +Scanner) =====\n');
for k = 1:3
    dF_abs = abs(coefF(:,k) - coefB(:,k));
    dS_abs = abs(coefS(:,k) - coefB(:,k));

    dF_pct = dF_abs ./ max(abs(coefB(:,k)), eps);
    dS_pct = dS_abs ./ max(abs(coefB(:,k)), eps);

    rhoFD = corr(coefB(:,k), coefF(:,k), 'Type','Spearman', 'Rows','complete');
    rhoSC = corr(coefB(:,k), coefS(:,k), 'Type','Spearman', 'Rows','complete');

    fprintf('\n%s:\n', coef_names{k});
    fprintf('  +FD:     median |Δ| = %.3g, max %%Δ = %.2f%%, Spearman ρ = %.3f\n', ...
        median(dF_abs,'omitnan'), 100*max(dF_pct,[],'omitnan'), rhoFD);
    fprintf('  +Scanner: median |Δ| = %.3g, max %%Δ = %.2f%%, Spearman ρ = %.3f\n', ...
        median(dS_abs,'omitnan'), 100*max(dS_pct,[],'omitnan'), rhoSC);
end

%% ---- Compute SUR-style covariance for a chosen coefficient term ----
% Choose which term you want:
% kterm = 1 (cubic), 2 (quadratic), 3 (slope), 4 (intercept for base)
kterm = 2;  % example: quadratic

CovK_base = res_base.Sigma_e * res_base.invXX(kterm,kterm);
CovK_fd   = res_fd.Sigma_e   * res_fd.invXX(kterm,kterm);
CovK_sc   = res_sc.Sigma_e   * res_sc.invXX(kterm,kterm);

fprintf('\n===== CovK computed for term k=%d (%s) =====\n', kterm, coef_names{kterm});

%% ---- OPTIONAL: Compute pairwise p-values for coefficient differences (your heatmap input) ----
% This uses the SUR covariance to test pairwise differences:
% diff = beta_i - beta_j, Var(diff) = Cov(ii)+Cov(jj)-2Cov(ij)
[p_base, z_base] = pairwise_pvals_from_CovK(res_base.PCoef(:,kterm), CovK_base);
[p_fd,   z_fd]   = pairwise_pvals_from_CovK(res_fd.PCoef(:,kterm),   CovK_fd);
[p_sc,   z_sc]   = pairwise_pvals_from_CovK(res_sc.PCoef(:,kterm),   CovK_sc);

% Example quick comparison: correlation between -log10(p)*sign(z) maps (upper triangle)
map_base = zmap_upper(z_base, p_base);
map_fd   = zmap_upper(z_fd,   p_fd);
map_sc   = zmap_upper(z_sc,   p_sc);

fprintf('\nMap similarity (upper triangle only):\n');
fprintf('  Base vs +FD:     Spearman ρ = %.3f\n', corr(map_base, map_fd, 'Type','Spearman', 'Rows','complete'));
fprintf('  Base vs +Scanner: Spearman ρ = %.3f\n', corr(map_base, map_sc, 'Type','Spearman', 'Rows','complete'));

%% ---- OPTIONAL: Test FD/scanner regressor significance per network ----
% FD term is column 4 in X_FD; scanner term is column 4 in X_sc
pFD = term_pvals_per_network(res_fd, 4);
pSC = term_pvals_per_network(res_sc, 4);

fprintf('\n===== FD regressor p-values (per network) =====\n');
disp(table(string(net(:)), pFD, 'VariableNames', {'Network','p_FD'}));

fprintf('\n===== Scanner regressor p-values (per network) =====\n');
disp(table(string(net(:)), pSC, 'VariableNames', {'Network','p_Scanner'}));

%% ============================================================
%  Local functions
%% ============================================================

function out = fit_all_networks(T4, net, X)
    Nnet = numel(net);
    N = size(X,1);
    p = size(X,2);

    PCoef  = zeros(Nnet,p);
    Sigma2 = zeros(Nnet,1);
    R      = zeros(N,Nnet);
    R2     = zeros(Nnet,1);
% y1(:,1)=T4.AudCor;
% y1(:,2)=T4.AudIR;
% y1(:,3)=T4.AudVoxelInt;
% y1(:,4)=T4.AudNOV;
% y1(:,5)=T4.AudWADCOM;

    for n = 1:Nnet
        y = T4.([net{n} 'WADCOM']);
        y = y(:);

        beta = X \ y;
        yhat = X * beta;
        res  = y - yhat;

        PCoef(n,:) = beta.';
        Sigma2(n)  = sum(res.^2)/(N - p);
        R(:,n)     = res;

        SSres = sum(res.^2);
        SStot = sum((y - mean(y,'omitnan')).^2);
        R2(n) = 1 - (SSres / SStot);
    end

    invXX   = inv(X'*X);
    Sigma_e = (R' * R) / (N - p);

    out.PCoef   = PCoef;
    out.Sigma2  = Sigma2;
    out.R       = R;
    out.R2      = R2;
    out.invXX   = invXX;
    out.Sigma_e = Sigma_e;
    out.N = N;
    out.p = p;
end

function [pMat, zMat] = pairwise_pvals_from_CovK(betaVec, CovK)
    % betaVec: [Nnet x 1] coefficients for one term
    % CovK:    [Nnet x Nnet] covariance of that coefficient across networks
    Nnet = numel(betaVec);
    pMat = nan(Nnet);
    zMat = nan(Nnet);

    for i = 1:Nnet
        for j = i+1:Nnet
            diff = betaVec(i) - betaVec(j);
            v = CovK(i,i) + CovK(j,j) - 2*CovK(i,j);
            se = sqrt(max(v, eps));
            z  = diff / se;

            % two-sided normal approx
            p  = 2*normcdf(-abs(z), 0, 1);

            pMat(i,j) = p;
            zMat(i,j) = z;
        end
    end
end

function vec = zmap_upper(zMat, pMat)
    % Returns vector of (-log10(p) * sign(z)) for upper triangle entries
    Nnet = size(pMat,1);
    mask = triu(true(Nnet),1);
    p = pMat(mask);
    z = zMat(mask);
    vec = -log10(p) .* sign(z);
end

function pTerm = term_pvals_per_network(res, termCol)
    % Approximate per-network p-values for a specific regressor using:
    % t = b / sqrt(sigma^2 * inv(X'X)(col,col)), df = N - p
    Nnet = size(res.PCoef,1);
    df = res.N - res.p;
    pTerm = nan(Nnet,1);

    for n = 1:Nnet
        b  = res.PCoef(n, termCol);
        se = sqrt(res.Sigma2(n) * res.invXX(termCol, termCol));
        t  = b / max(se, eps);
        pTerm(n) = 2*tcdf(-abs(t), df);
    end
end

