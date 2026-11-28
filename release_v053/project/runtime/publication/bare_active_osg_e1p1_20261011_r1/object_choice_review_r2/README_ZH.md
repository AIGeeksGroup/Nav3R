# 物体选择重评与匿名核验包

主人工评分尚未完成，`reviewer_1.json` 和 `reviewer_2.json` 中答案为空，不允许把自动分数回填成人工答案。

读图入口为 `REVIEW_GALLERY_ZH.md`。需要两位不同的真人各自填写一份JSON，只修改 reviewer_name、各卡的 label 和 note。label 只能为 correct / incorrect / uncertain。核验前不要看 private_mapping.json、自动评分或另一人的答案；来源外观仍可能暴露组别，不能称绝对双盲。

人工汇总命令（代码在上一级目录）：

```bash
python aggregate_human_review_r2.py --package object_choice_review_r2 --reviewer1 object_choice_review_r2/reviewer_1.json --reviewer2 object_choice_review_r2/reviewer_2.json --out object_choice_human_scores_r1
```

未填完、核验者相同或输出目录已有结果，程序拒绝生成成绩。两人意见不同保留为无法确定，不删除回合。目录中的 summary.json 是自动类别占优代理结果，仍依赖几何匹配，不能代替人工物体选择准确率。

原模型、权重、路线、选择和旧结果未变，详见上一级 `METRIC_REVISION_R2_PLAN_ZH.md`。
