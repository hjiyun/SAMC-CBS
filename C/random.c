void random_index( int p, int *ind)
{
  double r;
  int i, k, temp,j;
  for (i=1;i<=p;i++) { ind[i] = i;}
  for (i=1; i<p; i++){
    r = rand()*1.0/RAND_MAX;
    k = floor(r*(p+1-i))+1; 
    if (k>p+1-i) k = p+1-i;
    temp = ind[k+i-1];
    for (j=i+k-1; j>i;j--) ind[j] = ind[j-1];
    ind[i] = temp;
  }
}
