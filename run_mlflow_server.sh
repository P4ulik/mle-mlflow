export MLFLOW_S3_ENDPOINT_URL=https://hb.ru-msk.vkcloud-storage.ru
export AWS_ACCESS_KEY_ID=9GVCN2UCNwHKBSUY817Gpz
export AWS_SECRET_ACCESS_KEY=4RtCJvvNB2xgLQpc2jA19Sk68SPgxztBjoKgbEFid8yu
export AWS_BUCKET_NAME=mle-20261028-7df4b61148b3

mlflow server \
  --backend-store-uri postgresql://mle_20261028_7df4b61148b3:Aa9_fDctyaLCes4x1frtN9etFOMv05AX2CmDOSDVX7k@pg.plg.education-services.ru:5432/mle_20261028_7df4b61148b3 \
    --default-artifact-root s3://mle-20261028-7df4b61148b3 \
    --no-serve-artifacts