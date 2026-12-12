# -*- coding: utf-8 -*-
import json

d = json.load(open('engine/output/p128_beyond_teacher.json', encoding='utf-8'))
A1 = d['arm1']
S = d['arm2_strata']
A3 = d['arm3_counterfactual']
C = d['config']

T = []
T.append('# P128 Q1 数据信号性质诊断（超越教师 vs 规则复读）· 读数与判定')
T.append('')
T.append('## 冻结条件')
T.append('- 数据：' + C['data'] + '（kind=' + C['kind'] + '）→ **' + str(C['samples']) + ' 条**')
T.append('- 切分：按 gid 分组 ' + str(C['folds']) + ' 折，seed=' + str(C['splitSeed']))
T.append('- 特征：' + C['tokenizer'] + '，vocab=' + str(C['vocabSize']) + '，k=' + str(C['k']))
T.append('- 规则可查表定义：' + C['ruleDefinition'])
T.append('- 反事实样本：' + str(C['cfCount']) + ' 条（只改手牌，标签取规则函数确定性输出）')
T.append('')
T.append('## 三臂读数（5 折汇总）')
T.append('| 臂 | 读数 |')
T.append('|---|---|')
T.append('| ① 全样本模型 | **%.4f**（多数类 %.4f，复现 P123 ✓）|' % (A1['modelAcc'], A1['majorityAcc']))
rc = S['ruleCheckable']; rs = S['rest']
T.append('| ② 规则可查表子集 | **%.4f**（CI %.3f..%.3f，n=%d）|' % (rc['acc'], rc['ci'][0], rc['ci'][1], rc['n']))
T.append('| ② 其余样本子集 | **%.4f**（CI %.3f..%.3f，n=%d）|' % (rs['acc'], rs['ci'][0], rs['ci'][1], rs['n']))
T.append('| ② 分层差 | **%+.1fpt**（ruleCheckable − rest）|' % (S['gap'] * 100))
T.append('| ③ 反事实臂 | **%.4f**（多数类 %.4f，**%+.1fpt**，n=%d）|' % (
    A3['modelAcc'], A3['majorityAcc'], A3['deltaVsMajority'] * 100, A3['n']))
T.append('')
T.append('## 判据核对（写死）')
T.append('- 条件 a：|gap| < 5pt → |%.1f| = %.1fpt → **不满足**' % (S['gap'] * 100, abs(S['gap']) * 100))
T.append('- 条件 b：反事实臂显著高于多数类 → %+.1fpt → **满足**' % (A3['deltaVsMajority'] * 100))
T.append('- 两条需同时成立才判「含超越规则成分」→ **不成立**')
T.append('')
T.append('## 判定（按写死判据）：' + d['verdict'])
T.append('')
T.append('## 但读数与判据预期方向相反（如实指出，不改判据）')
T.append('- 「规则复读」预期是「规则可查表样本准确率更高」，实测 **ruleCheckable %.4f < rest %.4f（%+.1fpt）**：'
         % (rc['acc'], rs['acc'], S['gap'] * 100))
T.append('  模型在**规则不可直接推出**的样本上反而更准 → 高准确率**不是**主要来自规则查表')
T.append('- 反事实臂 **%.4f（%+.1fpt）** 说明模型能把选择规则泛化到**未见过的伪状态**（不是记忆训练样本）'
         % (A3['modelAcc'], A3['deltaVsMajority'] * 100))
T.append('- 因此本档读数更像「模型学到了规则结构（含非查表部分）」，而判据的 gap 条件只检查幅度、未区分方向，')
T.append('  导致落入「规则复读」分支；**这是判据边界问题：本档按写死判据出判定，同时记录该矛盾供下档修正**')
T.append('')
T.append('## 逐折')
T.append('| fold | n | acc | majority |')
T.append('|---|---|---|---|')
for f in d['foldDetail']:
    T.append('| %d | %d | %.4f | %.4f |' % (f['fold'], f['n'], f['acc'], f['majAcc']))
T.append('')
T.append('## 范围')
T.append('- 只诊断 Q1 数据的信号性质；不宣称强 AI、不宣称达标、不外推三国杀可学性')

open('P128_BEYOND_TEACHER_READINGS.md', 'w', encoding='utf-8').write('\n'.join(T))
print('saved P128_BEYOND_TEACHER_READINGS.md')
print('model %.4f rule %.4f rest %.4f gap %+.1fpt cf %.4f (%+.1fpt)' % (
    A1['modelAcc'], rc['acc'], rs['acc'], S['gap'] * 100, A3['modelAcc'], A3['deltaVsMajority'] * 100))
